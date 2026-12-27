# Offline analysis of the tensors written by address_probe_hosts.py. CPU only.
#
# For every host, depth and readout it reports four numbers:
#
#   id_knn     56-way concept identity, nearest centroid over held-out views (leave one view out),
#              centred cosine. Is the concept in the address at all?
#   id_lin     56-way identity, multinomial logistic regression, train on even views / test on odd
#              and vice versa. Same question, with a learned readout.
#   cat_xfer   category of a NOVEL instance: leave one concept out, nearest category centroid built
#              from the other concepts (only categories with >= 2 concepts are scored). Does the
#              address encode what kind of object this is, in a way that generalises across assets?
#   text_zs    zero-shot text alignment: centred cosine of a concept's address (mean over its views)
#              against the shared stack's own state for each of the 31 category WORDS at the same
#              depth; top-1 accuracy. Is the address in the format the text side speaks?
#
#   python -m src.eval.address_probe_analyze data/exp/addr/*.pt --out results/rebuttal/addr_probe.json
import argparse
import json
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

POOLS = ["mean", "max", "center", "fg", "post", "grid2", "tokens"]


def centre(x):
    return x - x.reshape(-1, x.shape[-1]).mean(0)


def id_knn(X):
    """X [N, V, D] -> leave-one-view-out nearest-centroid accuracy."""
    N, V, D = X.shape
    Xc = F.normalize(centre(X), dim=-1)
    S = Xc.sum(1)                                                    # [N, D]
    hits = 0
    for v in range(V):
        x = Xc[:, v]                                                 # [N, D]
        C = S.unsqueeze(0).expand(N, N, D).clone()                   # centroid table per query
        C[torch.arange(N), torch.arange(N)] -= x                     # drop the query from its own
        C = F.normalize(C, dim=-1)
        sim = torch.einsum("qd,qnd->qn", x, C)
        hits += (sim.argmax(1) == torch.arange(N)).sum().item()
    return hits / (N * V)


def id_lin(X, dim=256, steps=300):
    """2-fold (even/odd views) multinomial logistic regression on PCA-reduced, standardised X."""
    N, V, D = X.shape
    accs = []
    for tr in (0, 1):
        A, B = X[:, tr::2], X[:, 1 - tr::2]
        a = A.reshape(-1, D)
        mu, sd = a.mean(0), a.std(0) + 1e-4
        a = (a - mu) / sd
        b = (B.reshape(-1, D) - mu) / sd
        U, S, Vt = torch.linalg.svd(a - a.mean(0), full_matrices=False)
        P = Vt[:dim].T
        za, zb = a @ P, b @ P
        s = za.std() + 1e-6
        za, zb = za / s, zb / s
        ya = torch.arange(N).repeat_interleave(A.shape[1])
        yb = torch.arange(N).repeat_interleave(B.shape[1])
        W = torch.zeros(za.shape[1], N, requires_grad=True)
        bb = torch.zeros(N, requires_grad=True)
        opt = torch.optim.LBFGS([W, bb], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(za @ W + bb, ya) + 1e-3 * (W ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        accs.append(((zb @ W + bb).argmax(1) == yb).float().mean().item())
    return float(np.mean(accs))


def cat_xfer(X, cats):
    """Leave-one-concept-out category prediction for concepts whose category has >= 2 members."""
    N, V, D = X.shape
    Xc = F.normalize(centre(X), dim=-1)
    words = sorted(set(cats))
    cnt = Counter(cats)
    ci = torch.tensor([words.index(c) for c in cats])
    hits, tot = 0, 0
    for n in range(N):
        if cnt[cats[n]] < 2:
            continue
        keep = torch.ones(N, dtype=torch.bool)
        keep[n] = False
        cent = torch.zeros(len(words), D)
        cent.index_add_(0, ci[keep], Xc[keep].sum(1))
        has = torch.zeros(len(words), dtype=torch.bool)
        has[ci[keep].unique()] = True
        cent = F.normalize(cent, dim=-1)
        sim = Xc[n] @ cent.T
        sim[:, ~has] = -9
        hits += (sim.argmax(1) == ci[n]).sum().item()
        tot += V
    return hits / max(1, tot)


def text_zs(X, W, cats, words):
    """Concept address (mean over views) vs category-word states, both centred; top-1 accuracy."""
    a = F.normalize(centre(X.mean(1)), dim=-1)                       # [N, D]
    w = F.normalize(W - W.mean(0), dim=-1)                           # [C, D]
    pred = (a @ w.T).argmax(1)
    return float(np.mean([words[p] == c for p, c in zip(pred.tolist(), cats)]))


def text_zs_cells(Xc, W, cats, words):
    """Spatial readouts: Xc [N, V, K, D]; a concept scores its best-matching cell per word."""
    a = F.normalize(Xc.mean(1) - Xc.mean((0, 1, 2)), dim=-1)          # [N, K, D]
    w = F.normalize(W - W.mean(0), dim=-1)
    sim = torch.einsum("nkd,cd->nkc", a, w).max(1).values
    pred = sim.argmax(1)
    return float(np.mean([words[p] == c for p, c in zip(pred.tolist(), cats)]))


def analyse(path, lin=True):
    b = torch.load(path, map_location="cpu", weights_only=False)
    cats, words = b["cats"], b["words"]
    rows = []
    for li, hs in enumerate(b["hs_index"]):
        W = b["word_states"][:, li].float()
        for pool in POOLS:
            if pool not in b:
                continue
            X = b[pool][:, :, li].float()
            r = {"block": hs - 1, "pool": pool}
            if pool == "grid2":
                r["text_zs"] = text_zs_cells(X, W, cats, words)
                X = X.flatten(2)
            elif pool == "tokens":
                r["text_zs"] = text_zs_cells(X, W, cats, words)
                # token level: every sampled position is its own view
                X = X.flatten(1, 2)
            else:
                r["text_zs"] = text_zs(X, W, cats, words)
            r["id_knn"] = id_knn(X)
            r["cat_xfer"] = cat_xfer(X, cats)
            if lin and pool in ("mean", "fg", "grid2"):
                r["id_lin"] = id_lin(X)
            rows.append(r)
        print(f"  {b['host']} block {hs - 1} done", flush=True)
    return {"host": b["host"], "n_blocks": b["n_blocks"], "grid": b["grid"],
            "fg_frac_mean": b.get("fg_frac_mean"), "n_concepts": len(cats),
            "n_categories": len(words),
            "chance": {"id": 1 / len(cats), "cat": 1 / len(words), "text_zs": 1 / len(words)},
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_lin", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    res = {}
    if os.path.exists(args.out):
        res = json.load(open(args.out))
    for p in args.paths:
        r = analyse(p, lin=not args.no_lin)
        res[r["host"]] = r
        json.dump(res, open(args.out, "w"), indent=1)
        print(f"== {r['host']} (blocks {r['n_blocks']}, chance id {r['chance']['id']:.3f}, "
              f"cat/text {r['chance']['cat']:.3f})")
        for pool in POOLS:
            rr = [x for x in r["rows"] if x["pool"] == pool]
            if not rr:
                continue
            for key in ("id_knn", "id_lin", "cat_xfer", "text_zs"):
                vals = [(x[key], x["block"]) for x in rr if key in x]
                if vals:
                    best = max(vals)
                    print(f"  {pool:7s} {key:8s} best {best[0]:.3f} @block {best[1]:3d}   "
                          + " ".join(f"{v:.2f}" for v, _ in vals))


if __name__ == "__main__":
    main()
