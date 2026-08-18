# How large is a difference that means nothing?
#
# Every interval elsewhere in this paper is a bootstrap over the eight CONCEPTS in a group. That
# captures "would this configuration look different on other concepts" and says nothing about
# "would this configuration look different if I trained it again". The two are not interchangeable,
# and we found out the hard way: two runs of an identical G-inject configuration landed at 0.758 and
# 0.469 generation identity.
#
# This aggregates four seeds per direction at a fixed configuration and reports, for each metric:
#   * the spread across runs (min-max, sd) of the group mean
#   * a run-level 95% interval, +-1.96 sd, which is the yardstick a single-run contrast must clear
#   * for comparison, the median WITHIN-run concept bootstrap width, to show which source dominates
#
#   python -m src.eval.aggregate_variance
import argparse
import glob
import json
import os
import re

import numpy as np

UND = ("understanding", "naming_4way")
GEN = ("generation", "top1_hit_rate")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def col(d, key, metric):
    if not d or key not in d:
        return []
    b = d[key]
    return [b[k][metric] for k in sorted(b) if b[k].get(metric) == b[k].get(metric)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/variance")
    ap.add_argument("--out", default="results/variance/summary_variance.json")
    args = ap.parse_args()
    from src.eval.metrics import bootstrap_ci

    runs = {}
    for p in sorted(glob.glob(f"{args.res}/v_*_eval_*.json")):
        m = re.match(r"v_(gen|und)_s(\d+)_seed(\d+)_eval_(und|gen)\.json", os.path.basename(p))
        if not m:
            continue
        d, steps, seed, side = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        key, metric = (UND if side == "und" else GEN)
        vals = col(load(p), key, metric)
        if vals:
            runs.setdefault((d, steps), {}).setdefault(side, {})[seed] = vals

    out = {}
    print("run-to-run spread at a FIXED configuration (4 seeds, 8 concepts each)")
    print(f"{'config':<22}{'metric':<16}{'per-seed means':<34}{'sd':>7}{'range':>8}"
          f"{'run 95%':>10}{'concept CI':>12}")
    print("-" * 110)
    for (d, steps), sides in sorted(runs.items()):
        for side, per_seed in sorted(sides.items()):
            seeds = sorted(per_seed)
            means = np.array([np.mean(per_seed[s]) for s in seeds])
            if len(means) < 2:
                continue
            sd = float(means.std(ddof=1))
            widths = [bootstrap_ci(per_seed[s], seed=0)[2] - bootstrap_ci(per_seed[s], seed=0)[1]
                      for s in seeds]
            role = "direct" if side == d else "cross"
            label = f"{d}-inject s{steps}"
            metric_name = f"{role}: {'naming' if side == 'und' else 'identity'}"
            out[f"{d}_s{steps}_{side}"] = {
                "role": role, "seeds": seeds, "per_seed_mean": means.tolist(),
                "sd": sd, "min": float(means.min()), "max": float(means.max()),
                "run_ci_halfwidth": float(1.96 * sd),
                "median_concept_ci_width": float(np.median(widths))}
            print(f"{label:<22}{metric_name:<16}"
                  f"{' '.join(f'{x:.3f}' for x in means):<34}{sd:>7.3f}"
                  f"{means.max()-means.min():>8.3f}{1.96*sd:>10.3f}"
                  f"{np.median(widths):>12.3f}")

    if out:
        crosses = [v for v in out.values() if v["role"] == "cross"]
        if crosses:
            worst = max(c["run_ci_halfwidth"] for c in crosses)
            out["headline"] = {
                "max_cross_run_ci_halfwidth": worst,
                "note": ("a single-run difference on a cross-task metric smaller than about "
                         f"{2*worst:.2f} is not distinguishable from re-running the same "
                         "configuration")}
            print(f"\nA single-run cross-task difference below ~{2*worst:.2f} is indistinguishable "
                  f"from a re-run of the SAME configuration.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
