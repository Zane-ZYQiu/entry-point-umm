# Honest statistics for the semantic-address-retrieval correlation.
#
# The pooled Spearman over "40 configurations" (rho = +0.70, p = 4.7e-7) treats those points as 40
# independent systems. They are not, in three separate ways:
#
#   1. Duplicates. Some tags are the same configuration under two names -- the n=60 data-size point
#      is the full-data run with the same seed, and the placement `both` cell is the main run.
#      Deterministic training makes these agree to three decimals, which the correlation reads as
#      confirmation.
#   2. Clustering. The points come from a handful of sweeps (capacity, placement, data size,
#      recipe). Within a sweep the runs share concepts, model, data and code path, so a family that
#      happens to trend inflates the pooled statistic far more than its true information content.
#   3. One model, one concept group. Every point is BAGEL on g0, so the p-value answers "could this
#      arise by chance among these 40 rows", not "does the relationship hold for unified models".
#
# None of that means the relationship is not there -- it means the number quoted for it must be an
# effect size with a cluster-aware interval and an out-of-family generalisation check, not a
# p-value from an independence assumption nobody believes. This script computes:
#
#   * the pooled rho after de-duplication, reported without a p-value;
#   * per-family rho, so a reader can see whether it holds inside sweeps or only across them;
#   * leave-one-family-out rho, the sensitivity of the headline to any single sweep;
#   * a family-clustered bootstrap CI (resample families, then rows within family);
#   * out-of-family prediction: fit on the other families and predict the held-out family's
#     configurations. Read the MAE, not the rho: a monotone linear fit preserves order, so the
#     Spearman of predicted-against-actual is arithmetically the same number as the within-family
#     rho and is not additional evidence. The MAE is, and it is what decides whether SAR is a
#     usable diagnostic for a configuration nobody has run.
#
#   python -m src.eval.sar_stats --summary results/probe/summary_probe.json \
#       --out results/probe/sar_stats.json --md
import argparse
import json

import numpy as np
from scipy import stats

RNG = np.random.default_rng(0)


def dedup(rows):
    """Drop rows that are the same configuration under another tag.

    Keyed on the measurements, not the tag: two adapters trained on identical data with identical
    seeds are the same observation however they are labelled, and rounding to 4 decimals is far
    finer than any real run-to-run difference (which the variance stage puts at ~0.29 on identity).
    """
    seen, keep, dropped = {}, [], []
    for r in rows:
        k = (round(r["sar_frozen_mrr"], 4), round(r["direct"], 4), round(r["cross"], 4))
        if k in seen:
            dropped.append((r["tag"], seen[k]))
            continue
        seen[k] = r["tag"]
        keep.append(r)
    return keep, dropped


def rho(x, y):
    return float(stats.spearmanr(x, y).statistic)


def cluster_bootstrap(rows, n_boot=10000):
    """Resample FAMILIES with replacement, then rows within each drawn family.

    The unit of independence is the sweep, not the run, so this is the interval that survives the
    objection. It is much wider than the naive one, which is the point.
    """
    fams = sorted({r["family"] for r in rows})
    by_fam = {f: [r for r in rows if r["family"] == f] for f in fams}
    out = []
    for _ in range(n_boot):
        drawn = RNG.choice(len(fams), size=len(fams), replace=True)
        samp = []
        for i in drawn:
            g = by_fam[fams[i]]
            idx = RNG.integers(0, len(g), size=len(g))
            samp.extend(g[j] for j in idx)
        x = np.array([r["sar_frozen_mrr"] for r in samp])
        y = np.array([r["cross"] for r in samp])
        if len(set(x.tolist())) < 3 or len(set(y.tolist())) < 3:
            continue
        out.append(rho(x, y))
    a = np.array(out)
    return float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/probe/summary_probe.json")
    ap.add_argument("--out", default="results/probe/sar_stats.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    rows = [r for r in json.load(open(args.summary))["rows"]
            if r.get("cross") is not None and r.get("direct") is not None
            and r.get("family") != "anchor"]
    kept, dropped = dedup(rows)
    x = np.array([r["sar_frozen_mrr"] for r in kept])
    y = np.array([r["cross"] for r in kept])
    fams = sorted({r["family"] for r in kept})

    res = {"n_before_dedup": len(rows), "n": len(kept),
           "dropped": [{"tag": a, "duplicate_of": b} for a, b in dropped],
           "families": {f: sum(1 for r in kept if r["family"] == f) for f in fams},
           "pooled_rho": rho(x, y)}

    res["per_family"] = {}
    for f in fams:
        sub = [r for r in kept if r["family"] == f]
        if len(sub) >= 4:
            res["per_family"][f] = {
                "n": len(sub),
                "rho": rho([r["sar_frozen_mrr"] for r in sub], [r["cross"] for r in sub])}

    res["leave_one_family_out"] = {}
    for f in fams:
        sub = [r for r in kept if r["family"] != f]
        if len(sub) >= 6:
            res["leave_one_family_out"][f] = {
                "n": len(sub),
                "rho": rho([r["sar_frozen_mrr"] for r in sub], [r["cross"] for r in sub])}

    m, lo, hi, nb = cluster_bootstrap(kept)
    res["cluster_bootstrap"] = {"mean": m, "lo": lo, "hi": hi, "n_resamples": nb}

    # out-of-family prediction: rank the unseen family's configurations from a fit that never saw it
    res["out_of_family"] = {}
    for f in fams:
        tr = [r for r in kept if r["family"] != f]
        te = [r for r in kept if r["family"] == f]
        if len(te) < 4 or len(tr) < 6:
            continue
        slope, icept = np.polyfit([r["sar_frozen_mrr"] for r in tr], [r["cross"] for r in tr], 1)
        pred = [slope * r["sar_frozen_mrr"] + icept for r in te]
        act = [r["cross"] for r in te]
        res["out_of_family"][f] = {
            "n": len(te), "rho": rho(pred, act),
            "mae": float(np.mean(np.abs(np.array(pred) - np.array(act))))}

    json.dump(res, open(args.out, "w"), indent=2)

    print(f"de-duplicated {len(rows)} -> {len(kept)} configurations")
    for a, b in dropped:
        print(f"   dropped {a}  (same configuration as {b})")
    print(f"families: {res['families']}")
    print(f"pooled rho = {res['pooled_rho']:+.3f}")
    print(f"cluster bootstrap over families: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("per family:            " + "  ".join(
        f"{k} {v['rho']:+.2f} (n={v['n']})" for k, v in res["per_family"].items()))
    print("leave-one-family-out:  " + "  ".join(
        f"-{k} {v['rho']:+.2f}" for k, v in res["leave_one_family_out"].items()))
    print("out-of-family predict: " + "  ".join(
        f"{k} rho {v['rho']:+.2f} mae {v['mae']:.3f}" for k, v in res["out_of_family"].items()))

    if args.md:
        print("\n--- markdown ---\n")
        print(f"| family | n | ρ within | ρ without | ρ predicting it from the others | MAE |")
        print("|---|---|---|---|---|---|")
        for f in fams:
            w = res["per_family"].get(f, {})
            o = res["leave_one_family_out"].get(f, {})
            p = res["out_of_family"].get(f, {})
            def fm(d, k, s="{:+.2f}"):
                return s.format(d[k]) if k in d else "—"
            print(f"| {f} | {res['families'][f]} | {fm(w,'rho')} | {fm(o,'rho')} | "
                  f"{fm(p,'rho')} | {fm(p,'mae','{:.3f}')} |")
        print(f"| **pooled** | **{len(kept)}** | **{res['pooled_rho']:+.2f}** "
              f"[{lo:+.2f}, {hi:+.2f}] | — | — | — |")


if __name__ == "__main__":
    main()
