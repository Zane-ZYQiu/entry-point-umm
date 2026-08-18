# D3-4 go/no-go summary: compares C0 (base) vs direct-training accuracy per side and
# prints a verdict. GO if direct >> C0 and near the task ceiling for BOTH sides.
import argparse
import json
import os

import numpy as np


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def mean_metric(per_concept, key):
    vals = [v[key] for v in per_concept.values() if key in v and v[key] == v[key]]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="results/sanity")
    args = ap.parse_args()
    R = args.res_dir

    print("\n================ GO / NO-GO SANITY ================")
    verdict_ok = True

    # generation side. Two signals: (i) DINOv2 top-1 retrieval (needs visually DISTINCT
    # concepts to be meaningful — procedural blobs confuse it), and (ii) absolute
    # similarity of generated images to the correct concept, which is robust to
    # concept-similarity and directly says "did the model learn to draw {name}".
    c0g, dg = load(f"{R}/C0_gen.json"), load(f"{R}/direct_gen.json")
    if c0g and dg:
        base = mean_metric(c0g["generation"], "top1_hit_rate")
        direct = mean_metric(dg["generation"], "top1_hit_rate")
        base_sim = mean_metric(c0g["generation"], "mean_sim_correct")
        direct_sim = mean_metric(dg["generation"], "mean_sim_correct")
        chance = next(iter(dg["generation"].values())).get("chance", float("nan"))
        print(f"[GEN] DINOv2 top1 retrieval  chance={chance:.2f}  "
              f"C0(base)={base:.3f}  direct={direct:.3f}")
        print(f"[GEN] DINOv2 sim to correct  C0(base)={base_sim:.3f}  direct={direct_sim:.3f} "
              f"({direct_sim/max(base_sim,1e-3):.1f}x)")
        # learned-to-draw signal: similarity jumps a lot; retrieval is a bonus.
        ok_sim = direct_sim >= 0.35 and direct_sim > base_sim + 0.2
        ok_ret = direct >= max(0.6, 2 * chance) and direct > base + 0.2
        ok = ok_sim or ok_ret
        verdict_ok &= ok
        print(f"      -> {'PASS' if ok else 'FAIL'} "
              f"(sim-jump {'PASS' if ok_sim else 'fail'} | retrieval {'PASS' if ok_ret else 'fail'})")
    else:
        print("[GEN] results missing"); verdict_ok = False

    # understanding side
    c0u, du = load(f"{R}/C0_und.json"), load(f"{R}/direct_und.json")
    if c0u and du:
        for key, chance in [("naming_4way", 0.25), ("existence_bacc", 0.5), ("open_naming", 0.0)]:
            base = mean_metric(c0u["understanding"], key)
            direct = mean_metric(du["understanding"], key)
            print(f"[UND] {key:15s} chance={chance:.2f}  C0(base)={base:.3f}  direct={direct:.3f}")
        nm_base = mean_metric(c0u["understanding"], "naming_4way")
        nm_direct = mean_metric(du["understanding"], "naming_4way")
        ok = nm_direct >= 0.6 and nm_direct > nm_base + 0.2
        verdict_ok &= ok
        print(f"      -> {'PASS' if ok else 'FAIL'} (direct 4-way naming should be high & >> base)")
    else:
        print("[UND] results missing"); verdict_ok = False

    print("--------------------------------------------------")
    print(f"VERDICT: {'GO  (direct-training upper bound reached; proceed to main experiments)' if verdict_ok else 'NO-GO (tune rank/lr/data before scaling)'}")
    print("==================================================\n")


if __name__ == "__main__":
    main()
