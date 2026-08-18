# Discovery set versus confirmation set.
#
# Group g0 is where every contrast in this paper was found. The other six groups were rendered,
# trained and evaluated afterwards, with the contrast list already fixed, so they function as a
# held-out confirmation set -- provided we actually report them separately instead of pooling all
# seven and quoting the pooled number as if it were independent of the search that produced it.
#
# This script does that split. It answers two different questions:
#
#   does the effect replicate?   -- sign and interval on g1-g6 alone
#   by how much did looking at   -- the ratio of the discovery estimate to the confirmation
#   g0 first inflate it?            estimate, which is the winner's curse made numerical
#
# Both matter. A contrast that replicates at 6/6 but at half the size it was discovered at is a
# real effect that was reported too large, and a paper that only prints the pooled value hides
# that.
import argparse
import json
import os

import numpy as np

R = "results/scale"
NAM, IDN = "naming_4way", "top1_hit_rate"
DISCOVERY = ["g0"]
CONFIRMATION = [f"g{i}" for i in range(1, 7)]

# (label, arm A, arm B) -- exactly the contrasts the paper argues from, fixed before this split
CONTRASTS = [
    ("anchor @14 vs @ final norm -- identity",
     ("anconly_L14", "gen", IDN), ("anconly_fin", "gen", IDN)),
    ("anchor @14 vs @ final norm -- name matching",
     ("anconly_L14", "und", NAM), ("anconly_fin", "und", NAM)),
    ("anchor @14 alone vs G-inject -- name matching",
     ("anconly_L14", "und", NAM), ("gen_both", "und", NAM)),
    ("carrier: shared MLP vs shared attention -- export",
     ("und_ffn", "gen", IDN), ("und_attn", "gen", IDN)),
    ("anchor @14 alone vs G-inject -- identity",
     ("anconly_L14", "gen", IDN), ("gen_both", "gen", IDN)),
    ("G-inject into shared MLP vs default -- identity",
     ("gen_mlp", "gen", IDN), ("gen_both", "gen", IDN)),
]


def group_mean(tag, g, side, key):
    p = f"{R}/s_{g}_{tag}_eval_{side}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))["understanding" if side == "und" else "generation"]
    v = [x[key] for x in d.values() if x.get(key) is not None]
    return float(np.mean(v)) if v else None


def diffs(arm_a, arm_b, groups):
    out = []
    for g in groups:
        a = group_mean(arm_a[0], g, arm_a[1], arm_a[2])
        b = group_mean(arm_b[0], g, arm_b[1], arm_b[2])
        if a is not None and b is not None:
            out.append(a - b)
    return np.array(out)


def summarise(d, rng):
    if d.size == 0:
        return None
    rec = {"mean": float(d.mean()), "n": int(d.size),
           "agree": int((np.sign(d) == np.sign(d.mean())).sum())}
    if d.size > 1:
        bs = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(10000)]
        rec["lo"], rec["hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/scale/discovery_confirmation.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    rows = []
    for label, a, b in CONTRASTS:
        rec = {"contrast": label}
        for name, groups in [("all", DISCOVERY + CONFIRMATION),
                             ("discovery", DISCOVERY), ("confirmation", CONFIRMATION)]:
            rec[name] = summarise(diffs(a, b, groups), rng)
        if rec["discovery"] and rec["confirmation"] and abs(rec["confirmation"]["mean"]) > 1e-9:
            rec["inflation"] = rec["discovery"]["mean"] / rec["confirmation"]["mean"]
        rows.append(rec)
    json.dump({"discovery": DISCOVERY, "confirmation": CONFIRMATION, "rows": rows},
              open(args.out, "w"), indent=2)

    def fmt(r):
        if not r:
            return "—"
        s = f"{r['mean']:+.3f}"
        if "lo" in r:
            s += f" [{r['lo']:+.2f}, {r['hi']:+.2f}]"
        return s + f" {r['agree']}/{r['n']}"

    shrunk = sum(1 for r in rows if r.get("inflation", 0) > 1)
    for r in rows:
        print(f"{r['contrast']}\n   discovery (g0)      {fmt(r['discovery'])}"
              f"\n   confirmation (g1-6) {fmt(r['confirmation'])}"
              f"\n   pooled              {fmt(r['all'])}"
              + (f"\n   discovery/confirmation = {r['inflation']:.2f}x\n"
                 if "inflation" in r else "\n"))
    print(f"{shrunk} of {len(rows)} contrasts are SMALLER on the confirmation set than on the "
          f"discovery set.")

    if args.md:
        print("\n--- markdown ---\n")
        print("| contrast | discovery (g0) | confirmation (g1–g6) | pooled | discovery / confirmation |")
        print("|---|---|---|---|---|")
        for r in rows:
            infl = f"{r['inflation']:.2f}×" if "inflation" in r else "—"
            print(f"| {r['contrast']} | {fmt(r['discovery'])} | {fmt(r['confirmation'])} | "
                  f"{fmt(r['all'])} | {infl} |")


if __name__ == "__main__":
    main()
