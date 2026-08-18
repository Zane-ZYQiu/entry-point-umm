# Did we bind an entity, or rename a category?
#
# Three fine-grained groups, each four same-category sibling pairs. Four numbers per condition:
#
#   top1        24-way DINOv2 retrieval, the paper's standard identity metric -- but on a bank that
#               now contains, for every concept, another asset of the same category. Drawing a
#               generic member of the category no longer wins.
#   pair2       target vs its sibling alone. Same category on both sides, chance 0.5, no category
#               information available at all. This is the number that settles the objection.
#   top1_clip   the same 24-way retrieval under CLIP's vision tower instead of DINOv2, so the
#               verdict cannot be an artefact of one encoder's similarity.
#   sib2        understanding side: choose between the two same-category names given an image.
#
# Contrasts are paired within group and bootstrapped over the three groups, matching the protocol
# used for the seven-group scale-up.
import argparse
import glob
import json
import os

import numpy as np

RNG = np.random.default_rng(0)
CONDS = ["base", "gen_both", "und_both", "anc_L14", "anconly_L14", "ti_L7"]
LABEL = {"base": "untouched model", "gen_both": "G-inject (flow matching)",
         "und_both": "U-inject (LM CE)", "anc_L14": "anchor @14 + flow matching",
         "anconly_L14": "anchor @14 alone", "ti_L7": "closed-form patch @ L7"}
GROUPS = ["fg0", "fg1", "fg2"]


def load(res, g, tag, side):
    p = f"{res}/fg_{g}_{tag}_eval_{side}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def vals(j, side, key):
    if not j:
        return []
    d = j["understanding" if side == "und" else "generation"]
    return [v[key] for v in d.values() if v.get(key) is not None]


def boot(a, n=10000):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [a[RNG.integers(0, a.size, a.size)].mean() for _ in range(n)]
    return float(a.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/finegrained")
    ap.add_argument("--out", default="results/finegrained/summary_finegrained.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    table = {}
    for tag in CONDS:
        rec = {}
        for key, side, col in [("top1", "gen", "top1_hit_rate"),
                               ("top1_coarse", "gen", "top1_coarse"),
                               ("pair2", "gen", "pair2_acc"),
                               ("top1_clip", "gen", "top1_clip"),
                               ("pair2_clip", "gen", "pair2_clip"),
                               ("match4", "und", "name matching"),
                               ("sib2", "und", "naming_2way_sibling")]:
            c = "naming_4way" if col == "name matching" else col
            per_group, pooled = {}, []
            for g in GROUPS:
                v = vals(load(args.res, g, tag, side), side, c)
                if v:
                    per_group[g] = float(np.mean(v))
                    pooled.extend(v)
            if pooled:
                m, lo, hi = boot(pooled)
                gs = np.array(list(per_group.values()))
                rec[key] = {"mean": m, "lo": lo, "hi": hi, "n": len(pooled),
                            "per_group": per_group,
                            "group_sd": float(gs.std(ddof=1)) if gs.size > 1 else None}
        if rec:
            table[tag] = rec
    out = {"table": table, "groups": GROUPS,
           "chance": {"top1": 1 / 24, "pair2": 0.5, "match4": 0.25, "sib2": 0.5}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)

    def cell(tag, key):
        r = table.get(tag, {}).get(key)
        return "—" if not r else f"{r['mean']:.3f} [{r['lo']:.2f}, {r['hi']:.2f}]"

    print(f"\n{'condition':30s}{'coarse':>22s}{'fine':>22s}{'pair2':>22s}{'sib 2-way':>22s}")
    for tag in CONDS:
        if tag in table:
            print(f"{LABEL[tag]:30s}{cell(tag,'top1_coarse'):>22s}{cell(tag,'top1'):>22s}"
                  f"{cell(tag,'pair2'):>22s}{cell(tag,'sib2'):>22s}")

    if args.md:
        print("\n--- markdown ---\n")
        print("| condition | 24-way identity | vs sibling (chance .5) | 24-way, CLIP encoder "
              "| name matching | sibling 2-way (chance .5) |")
        print("|---|---|---|---|---|---|")
        for tag in CONDS:
            if tag in table:
                print(f"| {LABEL[tag]} | {cell(tag,'top1')} | {cell(tag,'pair2')} | "
                      f"{cell(tag,'top1_clip')} | {cell(tag,'match4')} | {cell(tag,'sib2')} |")


if __name__ == "__main__":
    main()
