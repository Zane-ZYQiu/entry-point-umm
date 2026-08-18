# Entry point held fixed, downstream computation removed.
#
# For each ablation window: the injected concept's identity, and -- from a separate run over
# ordinary prompts containing no pseudo-name -- how much general text-to-image ability that same
# window costs. The pre/post pair deletes the SAME number of blocks, so any difference between the
# arms is about where the deleted computation sat relative to the injection site, not about how
# damaged the model is.
#
# Read the table by rows of equal k. If the post arm loses identity while the pre arm keeps it at
# comparable prompt fidelity, the variable is computation-after-the-site. If identity tracks prompt
# fidelity instead, then layer count is all the depth sweep ever measured, and we say so.
import argparse
import json
import os

import numpy as np

RNG = np.random.default_rng(0)
KS = [2, 4, 6]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def ident(res, tag):
    j = load(f"{res}/dc_{tag}_eval_gen.json")
    if not j:
        return None
    v = [x["top1_hit_rate"] for x in j["generation"].values() if x.get("top1_hit_rate") is not None]
    if not v:
        return None
    a = np.array(v)
    bs = [a[RNG.integers(0, a.size, a.size)].mean() for _ in range(10000)]
    return {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": a.size,
            "blocks": j.get("ablated_blocks", [])}


def fidelity(res, tag):
    j = load(f"{res}/dc_{tag}_preserve.json")
    return None if not j else {"clip_t": j["prompt_fidelity_clip_t"],
                               "blocks": j.get("ablated_blocks", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/downstream")
    ap.add_argument("--out", default="results/downstream/summary_downstream.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    rows = []
    for tag in ["k0"] + [f"{w}{k}" for k in KS for w in ("pre", "post")]:
        i, f = ident(args.res, tag), fidelity(args.res, tag)
        if i or f:
            rows.append({"tag": tag, "identity": i, "fidelity": f})
    out = {"site": 7, "rows": rows}

    base_i = next((r["identity"]["mean"] for r in rows if r["tag"] == "k0" and r["identity"]), None)
    base_f = next((r["fidelity"]["clip_t"] for r in rows if r["tag"] == "k0" and r["fidelity"]), None)
    for r in rows:
        if r["identity"] and base_i is not None:
            r["d_identity"] = r["identity"]["mean"] - base_i
        if r["fidelity"] and base_f is not None:
            r["d_clip_t"] = r["fidelity"]["clip_t"] - base_f
    json.dump(out, open(args.out, "w"), indent=2)

    print(f"{'window':10s}{'blocks made identity':26s}{'concept identity':>26s}"
          f"{'prompt CLIP-T':>16s}{'ΔCLIP-T':>10s}")
    for r in rows:
        i, f = r["identity"], r["fidelity"]
        bl = str((i or f or {}).get("blocks", []))
        ids = f"{i['mean']:.3f} [{i['lo']:.2f}, {i['hi']:.2f}]" if i else "—"
        ft = f"{f['clip_t']:.4f}" if f else "—"
        df = f"{r.get('d_clip_t', float('nan')):+.4f}" if "d_clip_t" in r else "—"
        print(f"{r['tag']:10s}{bl:26s}{ids:>26s}{ft:>16s}{df:>10s}")

    if args.md:
        print("\n--- markdown ---\n")
        print("| blocks deleted | where | concept identity | prompt CLIP-T | ΔCLIP-T |")
        print("|---|---|---|---|---|")
        for r in rows:
            i, f = r["identity"], r["fidelity"]
            pre = r["tag"].startswith("pre")
            k = 0 if r["tag"] == "k0" else int(r["tag"][3:] if pre else r["tag"][4:])
            where = "—" if r["tag"] == "k0" else ("before the site" if pre else "after the site")
            ids = f"{i['mean']:.3f} [{i['lo']:.2f}, {i['hi']:.2f}]" if i else "—"
            ft = f"{f['clip_t']:.4f}" if f else "—"
            df = f"{r.get('d_clip_t', float('nan')):+.4f}" if "d_clip_t" in r else "—"
            print(f"| {k} | {where} | {ids} | {ft} | {df} |")


if __name__ == "__main__":
    main()
