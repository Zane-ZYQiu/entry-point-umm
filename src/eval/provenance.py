# Which measurements predate the seeding fix?
#
# For most of this project `--seed` did not seed Python's `random` or numpy, and BAGEL's packing
# pipeline draws from both. Two runs of a nominally identical configuration therefore saw different
# data orders and could land far apart (§4.14 measures how far: 0.29 on generation identity).
#
# What the fix does and does not change. It does NOT bias any measurement: a pre-fix run is still a
# valid sample from the same distribution as a post-fix run at the same configuration, because the
# unseeded draw was a draw, not a systematic error. What it changes is REPRODUCIBILITY -- before the
# fix, re-running the same command did not reproduce the same number -- and therefore how much
# weight a single-run contrast can carry. That is why the argument's load-bearing conditions were
# re-measured after the fix (the scale stage, seven groups) rather than merely disclaimed.
#
# This script labels every results file by the fix boundary so a reader can check any table's
# provenance instead of taking our word for it. The boundary is taken as the earliest artefact of
# the variance stage, which was written by post-fix code and was the first thing run after it.
#
#   python -m src.eval.provenance --md
import argparse
import collections
import glob
import json
import os
import time

# results dir -> the paper sections it feeds
FEEDS = {
    "results/main": "Tables 1-4, 7-9 (RQ1-RQ4, C0-C4)",
    "results/controls": "Table 5 (C2 text-only, C3 name-shuffle)",
    "results/capacity": "Tables 10-11 (constant-budget capacity, g0 + g1)",
    "results/method": "Tables 16-18 (matched-compute method sweep)",
    "results/recipe": "Table 19 (one adapter, both tasks)",
    "results/anchor": "Tables 12-14 (Semantic Anchoring, depth, task-off)",
    "results/variance": "Table 15 (run-to-run spread)",
    "results/entry": "Table 20 (entry-point sweep)",
    "results/scale": "Tables 21-22 (56 concepts, 7 groups)",
    "results/probe": "Fig. 5, Table 6 (SAR probe)",
    "results/rq5/harmon": "Table 9 (Harmon substrate replication)",
    "results/sharing": "Table 2 (measured parameter sharing)",
    "results/lit": "Table 23 (published-ablation meta-analysis)",
}


def boundary():
    var = sorted(glob.glob("results/variance/v_*_eval_*.json"), key=os.path.getmtime)
    assert var, "no variance artefacts: cannot locate the fix boundary"
    return os.path.getmtime(var[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="emit a markdown table for the appendix")
    ap.add_argument("--out", default="results/provenance.json")
    args = ap.parse_args()

    t_fix = boundary()
    b = collections.defaultdict(lambda: {"pre": 0, "post": 0})
    for p in glob.glob("results/**/*.json", recursive=True):
        base = os.path.basename(p)
        if base.startswith("summary") or base == "provenance.json":
            continue
        d = os.path.dirname(p)
        b[d]["pre" if os.path.getmtime(p) < t_fix else "post"] += 1

    rows = []
    for d in sorted(b):
        pre, post = b[d]["pre"], b[d]["post"]
        status = ("post-fix" if pre == 0 else "pre-fix" if post == 0 else "mixed")
        rows.append({"dir": d, "pre": pre, "post": post, "status": status,
                     "feeds": FEEDS.get(d, "-")})

    if args.md:
        print("| results directory | feeds | runs pre-fix | runs post-fix | status |")
        print("|---|---|---:|---:|---|")
        for r in rows:
            print(f"| `{r['dir']}` | {r['feeds']} | {r['pre']} | {r['post']} | {r['status']} |")
        print(f"\nBoundary: {time.strftime('%Y-%m-%d %H:%M', time.localtime(t_fix))} "
              f"(earliest post-fix artefact).")
    else:
        for r in rows:
            print(f"{r['dir']:<26}{r['pre']:>6} pre {r['post']:>6} post   {r['status']}")

    with open(args.out, "w") as f:
        json.dump({"boundary_epoch": t_fix, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
