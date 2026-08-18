# Merge sharded GenEval runs into one result file.
#
# A full 553-prompt pass is split across GPUs with --shard i/N; each shard writes its own JSON.
# This concatenates them, recomputes the overall and per-category means from the union of prompts,
# and refuses to write a merged file that is missing prompts, so a crashed shard can never be
# silently averaged away into a better-looking score.
#
#   python -m src.eval.merge_geneval --pattern 'results/recipe/geneval_base_shard*.json' \
#       --out results/recipe/geneval_base.json
import argparse
import glob
import json
import os

import numpy as np

EXPECTED = 553


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected", type=int, default=EXPECTED)
    ap.add_argument("--allow_partial", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    assert files, f"no shards matched {args.pattern}"
    rows, shards = [], []
    for f in files:
        d = json.load(open(f))
        rows.extend(d["per_prompt"])
        shards.append({"file": os.path.basename(f), "n": len(d["per_prompt"]),
                       "shard": d.get("shard")})
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "shards overlap: the same prompt id appears twice"
    if len(rows) != args.expected and not args.allow_partial:
        raise SystemExit(f"got {len(rows)}/{args.expected} prompts from {len(files)} shards "
                         f"-- a shard is missing or incomplete; pass --allow_partial to override")

    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["score"])
    out = {"n_prompts": len(rows), "shards": shards,
           "overall": float(np.mean([r["score"] for r in rows])),
           "by_category": {c: float(np.mean(v)) for c, v in sorted(by_cat.items())},
           "n_by_category": {c: len(v) for c, v in sorted(by_cat.items())},
           "per_prompt": sorted(rows, key=lambda r: r["id"]),
           "detector": "owlv2-base-patch16-ensemble (NOT official Mask2Former; deltas only)"}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"overall {out['overall']:.4f} over {out['n_prompts']} prompts")
    for c, v in out["by_category"].items():
        print(f"  {c:<16}{v:.3f}  (n={out['n_by_category'][c]})")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
