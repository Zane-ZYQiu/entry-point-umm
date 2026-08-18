# The scale-up: the paper's load-bearing conditions, re-measured over 56 concepts in 7 groups.
#
# Why seven groups of eight rather than one group of 56. Concept count per run is the difficulty of
# the task -- more concepts to keep apart, a wider retrieval -- so growing K would have produced
# numbers that cannot be compared with anything already measured. Seven disjoint groups keep the
# task fixed and give two independent error bars for the price of one: a 56-concept bootstrap, and a
# 7-run spread that finally answers "would this look different if I trained it again" with runs that
# differ in data as well as seed. Every group is scored against a 24-wide retrieval bank, the same
# width every earlier table used.
#
# For each contrast this reports the paired difference across GROUPS (the same seven groups on both
# sides), its bootstrap interval, and how many of the seven groups agree in sign -- which is the part
# that does not depend on any distributional assumption.
#
#   python -m src.eval.aggregate_scale
import argparse
import glob
import json
import os
import re

import numpy as np

UND = ("understanding", "naming_4way")
GEN = ("generation", "top1_hit_rate")

LABEL = {
    "gen_both": "G-inject (flow matching), shared+private",
    "und_both": "U-inject (LM CE), shared+private",
    "und_attn": "U-inject, shared ATTENTION only",
    "und_ffn": "U-inject, shared MLP only",
    "gen_mlp": "G-inject, shared MLP only",
    "anc_L14": "G-inject + anchor @ layer 14",
    "anconly_L14": "anchor @ layer 14 ALONE (task off)",
    "anconly_fin": "anchor @ final norm ALONE (task off)",
    "base": "untouched model",
}
ORDER = ["base", "gen_both", "und_both", "und_attn", "und_ffn", "gen_mlp",
         "anc_L14", "anconly_L14", "anconly_fin"]

# (name, condition A, condition B, side) -- A minus B, paired by group
CONTRASTS = [
    ("carrier: shared MLP vs shared attention (U-inject, export)", "und_ffn", "und_attn", "gen"),
    ("anchoring at layer 14 vs at the final norm (task off, naming)",
     "anconly_L14", "anconly_fin", "und"),
    ("anchoring at layer 14 vs at the final norm (task off, identity)",
     "anconly_L14", "anconly_fin", "gen"),
    ("anchor @14 alone vs the flow-matching objective (identity)", "anconly_L14", "gen_both", "gen"),
    ("anchor @14 alone vs G-inject (naming)", "anconly_L14", "gen_both", "und"),
    ("G-inject into the shared MLP vs shared+private (identity)", "gen_mlp", "gen_both", "gen"),
]


def col(d, key, metric):
    if not d or key not in d:
        return []
    b = d[key]
    return [b[k][metric] for k in sorted(b) if b[k].get(metric) == b[k].get(metric)]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def paired_boot(a, b, n=10000, seed=0):
    """Bootstrap the paired mean difference by resampling GROUPS, which is the unit that varies."""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/scale")
    ap.add_argument("--out", default="results/scale/summary_scale.json")
    ap.add_argument("--md", action="store_true", help="also emit the paper tables in markdown")
    args = ap.parse_args()
    from src.eval.metrics import bootstrap_ci

    # cond -> side -> group -> [per-concept values]
    data = {}
    for p in sorted(glob.glob(f"{args.res}/s_g*_eval_*.json")):
        m = re.match(r"s_(g\d)_(.+)_eval_(und|gen)\.json", os.path.basename(p))
        if not m:
            continue
        g, cond, side = m.groups()
        key, metric = (UND if side == "und" else GEN)
        vals = col(load(p), key, metric)
        if vals:
            data.setdefault(cond, {}).setdefault(side, {})[g] = vals

    out = {"conditions": {}, "contrasts": {}}
    print("\n===== 56 concepts, 7 disjoint groups of 8, 24-way retrieval throughout =====")
    print(f"{'condition':<42}{'und naming':>26}{'gen identity':>26}")
    print(f"{'':<42}{'56 concepts / 7 groups':>26}{'56 concepts / 7 groups':>26}")
    print("-" * 94)
    for cond in ORDER + sorted(c for c in data if c not in ORDER):
        if cond not in data:
            continue
        cells = []
        for side in ("und", "gen"):
            byg = data[cond].get(side, {})
            if not byg:
                cells.append("--")
                continue
            flat = [v for g in sorted(byg) for v in byg[g]]
            gmeans = [float(np.mean(byg[g])) for g in sorted(byg)]
            _, lo, hi = bootstrap_ci(flat)
            cells.append(f"{np.mean(flat):.3f} [{lo:.2f},{hi:.2f}] g±{np.std(gmeans):.3f}")
            out["conditions"].setdefault(cond, {})[side] = {
                "n_concepts": len(flat), "n_groups": len(gmeans),
                "mean": float(np.mean(flat)), "ci": [lo, hi],
                "group_means": gmeans, "group_sd": float(np.std(gmeans)),
                "group_range": [float(min(gmeans)), float(max(gmeans))]}
        print(f"{LABEL.get(cond, cond):<42}{cells[0]:>26}{cells[1]:>26}")
    print("\n'g±' is the standard deviation of the seven group means: the run-level spread that a "
          "concept bootstrap cannot see.")

    print(f"\n{'paired contrast (A - B, matched groups)':<58}{'diff [95% CI]':>26}{'sign':>9}")
    print("-" * 93)
    for label, ca, cb, side in CONTRASTS:
        A = data.get(ca, {}).get(side, {})
        B = data.get(cb, {}).get(side, {})
        gs = sorted(set(A) & set(B))
        if len(gs) < 3:
            continue
        a = [float(np.mean(A[g])) for g in gs]
        b = [float(np.mean(B[g])) for g in gs]
        d, lo, hi = paired_boot(a, b)
        agree = sum(1 for x, y in zip(a, b) if (x - y) * (1 if d >= 0 else -1) > 0)
        star = "*" if (lo > 0) == (hi > 0) else ""
        print(f"{label:<58}{f'{d:+.3f} [{lo:+.2f},{hi:+.2f}]{star}':>26}{f'{agree}/{len(gs)}':>9}")
        out["contrasts"][label] = {"diff": d, "ci": [lo, hi], "n_groups": len(gs),
                                   "sign_agree": agree, "A": ca, "B": cb, "side": side,
                                   "A_group_means": a, "B_group_means": b}
    print("\n* = the paired interval excludes zero. 'sign' counts groups agreeing with the mean "
          "direction; with seven groups, 7/7 is p = 0.016 under a sign test.")

    if args.md:
        print("\n<!-- TABLE22 -->\n")
        print("| condition | und naming | gen identity | groups |")
        print("|---|---|---|---|")
        for cond in ORDER:
            c = out["conditions"].get(cond)
            if not c:
                continue
            def cel(side):
                r = c.get(side)
                return ("—" if not r else
                        f"{r['mean']:.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] ±{r['group_sd']:.3f}")
            n = max((c[s]["n_groups"] for s in c), default=0)
            print(f"| {LABEL.get(cond, cond)} | {cel('und')} | {cel('gen')} | {n} |")
        print("\n<!-- TABLE22C -->\n")
        print("| paired contrast (matched groups) | difference [95% CI] | groups agreeing |")
        print("|---|---|---|")
        for label, r in out["contrasts"].items():
            star = "*" if (r["ci"][0] > 0) == (r["ci"][1] > 0) else ""
            print(f"| {label} | **{r['diff']:+.3f}** [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]{star} "
                  f"| {r['sign_agree']}/{r['n_groups']} |")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
