# Identity-vs-GenEval checkpoint curves (stage `curve`), with paired bootstrap CIs on GenEval.
#   python -m src.eval.aggregate_rebuttal_curve
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "results", "rebuttal")
GROUPS = ["g0", "g1", "g2"]
CURVES = [("g_all", "generation-only flow", [160, 320, 480, 640, 960]),
          ("j_all", "joint (flow + und)", [320, 640, 960]),
          ("anconly_L14", "anchor-only (no flow)", [160, 320, 480])]


def load(f):
    try:
        return json.load(open(os.path.join(RES, f)))
    except Exception:
        return None


def gen_id(d):
    return float(np.mean([v["top1_hit_rate"] for v in d["generation"].values()]))


def und_match(d):
    return float(np.mean([v["naming_4way"] for v in d["understanding"].values()]))


def per_prompt(d):
    return {p["id"]: p["score"] for p in d["per_prompt"]}


def paired_ci(base, conds, n=10000, seed=0):
    """Mean over groups of (cond - base), resampling prompts jointly across groups."""
    ids = sorted(base)
    diff = np.mean([[c[i] - base[i] for i in ids] for c in conds], axis=0)
    rng = np.random.default_rng(seed)
    bs = diff[rng.integers(0, len(ids), (n, len(ids)))].mean(1)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    base_d = load("geneval_base.json")
    base = per_prompt(base_d)
    b0 = base_d["overall"]
    out = {"base_geneval": b0, "rows": []}
    print(f"GenEval base {b0:.3f} (OWLv2-base); identity = generation-side top-1, "
          f"export = understanding 4-way matching")
    print(f"{'recipe':24s} {'step':>5s} | {'identity':>8s} {'und 4way':>8s} | {'GenEval':>7s} "
          f"{'delta [95% CI]':>24s} {'rel':>6s} | groups")
    for tag, label, steps in CURVES:
        for k in steps:
            key = lambda g: f"cv_{g}_{tag}_s{k}"
            ids = [gen_id(d) for g in GROUPS if (d := load(f"{key(g)}_eval_gen.json"))]
            uds = [und_match(d) for g in GROUPS if (d := load(f"{key(g)}_eval_und.json"))]
            gev = [d for g in GROUPS if (d := load(f"geneval_{key(g)}.json"))]
            row = {"recipe": tag, "step": k, "n_groups_geneval": len(gev),
                   "identity": float(np.mean(ids)) if ids else None,
                   "und_4way": float(np.mean(uds)) if uds else None,
                   "identity_per_group": ids,
                   "geneval_per_group": [d["overall"] for d in gev]}
            s = f"{label:24s} {k:5d} | " + (f"{row['identity']:8.3f}" if ids else f"{'-':>8s}") + \
                " " + (f"{row['und_4way']:8.3f}" if uds else f"{'-':>8s}") + " | "
            if gev:
                m, lo, hi = paired_ci(base, [per_prompt(d) for d in gev])
                row.update(geneval=b0 + m, delta=m, ci=[lo, hi], rel=-m / b0)
                s += f"{b0 + m:7.3f} {m:+.3f} [{lo:+.3f},{hi:+.3f}] {100 * -m / b0:5.1f}% | {len(gev)}"
            else:
                s += f"{'-':>7s}"
            out["rows"].append(row)
            print(s)
    json.dump(out, open(os.path.join(RES, "summary_curve.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
