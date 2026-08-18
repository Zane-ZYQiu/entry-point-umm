# The like-for-like weight curve, on all seven concept groups.
#
# tab:entry is the paper's central measurement and its weight arm was measured on g0 alone. Identity
# has a group spread of +/-0.10-0.17 even at eight concepts, so one group cannot distinguish the
# graded decline the paper now claims (0.930 -> 0.633 -> 0.406 -> 0.203 -> 0.055 across L14..L27)
# from a step. Seven groups turn each site into a bootstrap over groups, matching the protocol every
# other headline number already uses.
#
# Sites come from two stages, deliberately:
#   L3, L7, L10, L21, L24, L26, L27   -> results/anchor/ao_{g}_anconly_L{n}   (this sweep)
#   L14, final norm                   -> results/scale/s_{g}_anconly_{L14,fin} (already existed)
# Both were trained with identical recipes (480 steps, seed 42, anchor_weight 1, task_weight 0) and
# evaluated against the same bank_for(g), so they are one curve, not two.
import argparse
import json
import os

import numpy as np

RNG = np.random.default_rng(0)
GROUPS = [f"g{i}" for i in range(7)]
# (label, results-dir, filename stem) in stack order
SITES = [("L3", "anchor", "ao_{g}_anconly_L3"),
         ("L7", "anchor", "ao_{g}_anconly_L7"),
         ("L10", "anchor", "ao_{g}_anconly_L10"),
         ("L14", "scale", "s_{g}_anconly_L14"),
         ("L21", "anchor", "ao_{g}_anconly_L21"),
         ("L24", "anchor", "ao_{g}_anconly_L24"),
         ("L26", "anchor", "ao_{g}_anconly_L26"),
         ("L27", "anchor", "ao_{g}_anconly_L27"),
         ("norm", "scale", "s_{g}_anconly_fin")]


def load(root, res_dir, stem, g, side):
    p = os.path.join(root, "results", res_dir, stem.format(g=g) + f"_eval_{side}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    block = d["understanding" if side == "und" else "generation"]
    key = "naming_4way" if side == "und" else "top1_hit_rate"
    v = [x[key] for x in block.values() if isinstance(x, dict) and x.get(key) is not None]
    return float(np.mean(v)) if v else None


def boot_groups(per_group, n=10000):
    """Bootstrap over GROUPS, not concepts: groups are the independent replicates here."""
    a = np.array([v for v in per_group if v is not None], dtype=float)
    if a.size == 0:
        return None
    bs = [a[RNG.integers(0, a.size, a.size)].mean() for _ in range(n)]
    return {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)),
            "sd": float(a.std(ddof=1)) if a.size > 1 else None, "n_groups": int(a.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/anchor/summary_anchor_only_7g.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    table = {}
    for label, res_dir, stem in SITES:
        row = {}
        for side in ("gen", "und"):
            per = [load(args.root, res_dir, stem, g, side) for g in GROUPS]
            st = boot_groups(per)
            if st:
                st["per_group"] = {g: v for g, v in zip(GROUPS, per)}
                row[side] = st
        if row:
            table[label] = row

    # the contrast the paper leans on: every site against the final norm, paired within group
    contrasts = {}
    norm = {s: {g: load(args.root, "scale", "s_{g}_anconly_fin", g, s) for g in GROUPS}
            for s in ("gen", "und")}
    for label, res_dir, stem in SITES:
        if label == "norm":
            continue
        for side in ("gen", "und"):
            diffs = []
            for g in GROUPS:
                a = load(args.root, res_dir, stem, g, side)
                b = norm[side][g]
                if a is not None and b is not None:
                    diffs.append(a - b)
            if not diffs:
                continue
            st = boot_groups(diffs)
            st["agree"] = int(sum(1 for d in diffs if np.sign(d) == np.sign(np.mean(diffs))))
            st["k"] = len(diffs)
            contrasts.setdefault(label, {})[side] = st

    out = {"table": table, "contrasts": contrasts, "groups": GROUPS,
           "note": ("weight medium, anchor objective only (task loss off), 480 steps, seed 42; "
                    "bootstrap is over the seven groups")}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)

    print(f"\n{'site':>6s}  {'identity (gen)':>26s}  {'sd':>6s}  {'matching (und)':>26s}")
    for label, _, _ in SITES:
        r = table.get(label, {})
        g, u = r.get("gen"), r.get("und")
        gs = f"{g['mean']:.3f} [{g['lo']:.2f},{g['hi']:.2f}] n={g['n_groups']}" if g else "—"
        us = f"{u['mean']:.3f} [{u['lo']:.2f},{u['hi']:.2f}]" if u else "—"
        sd = f"{g['sd']:.3f}" if g and g["sd"] is not None else "—"
        print(f"{label:>6s}  {gs:>26s}  {sd:>6s}  {us:>26s}")

    print(f"\n{'site vs final norm':>20s}  {'identity diff':>28s}  {'groups':>7s}")
    for label in contrasts:
        c = contrasts[label].get("gen")
        if c:
            print(f"{label:>20s}  {c['mean']:+.3f} [{c['lo']:+.2f},{c['hi']:+.2f}]"
                  f"{'':>6s}  {c['agree']}/{c['k']}")

    if args.md:
        print("\n--- markdown ---\n")
        print("| entry point | identity, 7 groups | group sd | matching, 7 groups |")
        print("|---|---|---|---|")
        for label, _, _ in SITES:
            r = table.get(label, {})
            g, u = r.get("gen"), r.get("und")
            if not g:
                continue
            print(f"| {label} | {g['mean']:.3f} [{g['lo']:.2f}, {g['hi']:.2f}] "
                  f"| {g['sd']:.3f} | {u['mean']:.3f} [{u['lo']:.2f}, {u['hi']:.2f}] |")


if __name__ == "__main__":
    main()
