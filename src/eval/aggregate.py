# Aggregate the per-group eval JSONs written by run_matrix into the paper's core
# numbers: direct-training upper bounds, cross-task transfer, TransferRate + 95% CI
# (concept-level bootstrap), and the G<->U asymmetry. Also assembles the controls
# table (C2 text-only, C3 name-shuffle) and, if present, placement / data-size stages.
#
#   python -m src.eval.aggregate --res_dir results/main --out results/main/summary.json
import argparse
import glob
import json
import os

from src.eval.metrics import bootstrap_ci, transfer_rate

# primary metric per side (used for TransferRate); others reported alongside.
PRIMARY = {"und": "naming_4way", "gen": "top1_hit_rate"}
CHANCE = {"naming_4way": 0.25, "existence_bacc": 0.5, "open_naming": 0.0,
          "reverse_4way": 0.25, "top1_hit_rate": 1 / 24.0, "mean_sim_correct": None}
GROUPS = ["g0", "g1", "g2"]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def merge_groups(res_dir, tag, side):
    """Merge g0/g1/g2 files matching '{g}_{tag}_eval_{side}.json' into {name: metrics}."""
    out = {}
    for g in GROUPS:
        p = os.path.join(res_dir, f"{g}_{tag}_eval_{side}.json")
        d = load(p)
        if d:
            out.update(d.get("understanding" if side == "und" else "generation", {}))
    return out


def side_key(side):
    return "understanding" if side == "und" else "generation"


def col(per_concept, metric):
    """Ordered (name, value) list for a metric, skipping missing."""
    return {n: v[metric] for n, v in per_concept.items()
            if metric in v and v[metric] is not None}


def mean_ci(per_concept, metric, seed=0):
    vals = list(col(per_concept, metric).values())
    m, lo, hi = bootstrap_ci(vals, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}


def transfer_block(cross, zero, direct, metric, seed=0):
    """Per-concept TransferRate (cross vs zero, normalised by direct−zero) + CI."""
    c, z, d = col(cross, metric), col(zero, metric), col(direct, metric)
    names = [n for n in c if n in z and n in d]
    # group-scalar zero/direct (bootstrap means) as denominator anchors, plus a
    # per-concept variant where each concept uses its own zero/direct.
    z_mean = bootstrap_ci(list(z.values()), seed=seed)[0]
    d_mean = bootstrap_ci(list(d.values()), seed=seed)[0]
    tr_pc = [transfer_rate(c[n], z_mean, d_mean) for n in names]
    tr_m, tr_lo, tr_hi = bootstrap_ci(tr_pc, seed=seed)
    return {
        "metric": metric, "chance": CHANCE.get(metric),
        "acc_cross": mean_ci(cross, metric, seed),
        "acc_zeroshot": {"mean": z_mean},
        "acc_direct": {"mean": d_mean},
        "tr_mean": tr_m, "tr_lo": tr_lo, "tr_hi": tr_hi, "n_concepts": len(names),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default="results/main")
    ap.add_argument("--out", default="results/main/summary.json")
    args = ap.parse_args()
    R = args.res_dir

    c0_und = (load(f"{R}/C0_und.json") or {}).get("understanding", {})
    c0_gen = (load(f"{R}/C0_gen.json") or {}).get("generation", {})

    # direct upper bounds (train dir X, eval dir X) and cross transfer (eval other dir)
    direct_und = merge_groups(R, "und", "und")   # U-inject -> understanding
    direct_gen = merge_groups(R, "gen", "gen")   # G-inject -> generation
    cross_gU = merge_groups(R, "gen", "und")     # G-inject -> understanding  (G->U)
    cross_uG = merge_groups(R, "und", "gen")     # U-inject -> generation     (U->G)

    summary = {"n_concepts": len(c0_und) or len(c0_gen)}

    # ---- main transfer results -------------------------------------------------
    summary["understanding_metrics"] = {
        m: {"C0": mean_ci(c0_und, m), "direct": mean_ci(direct_und, m),
            "cross_GtoU": mean_ci(cross_gU, m)}
        for m in ("naming_4way", "existence_bacc", "reverse_4way", "open_naming")
        if c0_und}
    summary["generation_metrics"] = {
        m: {"C0": mean_ci(c0_gen, m), "direct": mean_ci(direct_gen, m),
            "cross_UtoG": mean_ci(cross_uG, m)}
        for m in ("top1_hit_rate", "mean_sim_correct")
        if c0_gen}

    if cross_gU and direct_und and c0_und:
        summary["TR_GtoU"] = transfer_block(cross_gU, c0_und, direct_und, PRIMARY["und"])
    if cross_uG and direct_gen and c0_gen:
        summary["TR_UtoG"] = transfer_block(cross_uG, c0_gen, direct_gen, PRIMARY["gen"])
    if "TR_GtoU" in summary and "TR_UtoG" in summary:
        summary["asymmetry"] = summary["TR_GtoU"]["tr_mean"] - summary["TR_UtoG"]["tr_mean"]

    # ---- controls: C2 text-only, C3 name-shuffle ------------------------------
    ctrl = {}
    c2_und = merge_groups(R, "text", "und")
    c2_gen = merge_groups(R, "text", "gen")
    if c2_und:
        ctrl["C2_text_und_naming4way"] = mean_ci(c2_und, "naming_4way")
    if c2_gen:
        ctrl["C2_text_gen_top1"] = mean_ci(c2_gen, "top1_hit_rate")
    c3_und = (load(f"{R}/g0_shuf_eval_und.json") or {}).get("understanding", {})
    c3_gen = (load(f"{R}/g0_shuf_eval_gen.json") or {}).get("generation", {})
    if c3_und:
        ctrl["C3_shuffle_und_naming4way"] = mean_ci(c3_und, "naming_4way")
    if c3_gen:
        ctrl["C3_shuffle_gen_top1"] = mean_ci(c3_gen, "top1_hit_rate")
    if ctrl:
        summary["controls"] = ctrl

    # ---- placement ablation (RQ4) ---------------------------------------------
    plc = {}
    for d in ("gen", "und"):
        for p in ("gen", "und", "both", "attn"):
            cross_side = "und" if d == "gen" else "gen"
            f = f"{R}/plc_g0_{d}_{p}_eval_{cross_side}.json"
            dd = load(f)
            if dd:
                pc = dd.get(side_key(cross_side), {})
                plc[f"{d}_inject/{p}"] = mean_ci(pc, PRIMARY[cross_side])
    if plc:
        summary["placement_cross"] = plc

    # ---- data-size curve -------------------------------------------------------
    ds = {}
    for n_img in (10, 30, 60):
        for d in ("gen", "und"):
            cross_side = "und" if d == "gen" else "gen"
            f = f"{R}/ds_g0_{d}_n{n_img}_eval_{cross_side}.json"
            dd = load(f)
            if dd:
                pc = dd.get(side_key(cross_side), {})
                ds[f"{d}_inject/n{n_img}"] = mean_ci(pc, PRIMARY[cross_side])
    if ds:
        summary["datasize_cross"] = ds

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=2)

    # ---- pretty print ----------------------------------------------------------
    def fmt(d):
        return f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]" if d and "lo" in d else \
               (f"{d['mean']:.3f}" if d else "-")
    print("\n================= CROSS-TASK TRANSFER SUMMARY =================")
    print(f"concepts: {summary['n_concepts']}")
    if "understanding_metrics" in summary:
        print("\n[Understanding]  metric            C0            direct         cross(G->U)")
        for m, b in summary["understanding_metrics"].items():
            print(f"  {m:16s} {fmt(b['C0']):>14s} {fmt(b['direct']):>14s} {fmt(b['cross_GtoU']):>14s}")
    if "generation_metrics" in summary:
        print("\n[Generation]     metric            C0            direct         cross(U->G)")
        for m, b in summary["generation_metrics"].items():
            print(f"  {m:16s} {fmt(b['C0']):>14s} {fmt(b['direct']):>14s} {fmt(b['cross_UtoG']):>14s}")
    if "TR_GtoU" in summary:
        t = summary["TR_GtoU"]
        print(f"\nTransferRate G->U ({t['metric']}): {t['tr_mean']:.3f} "
              f"[{t['tr_lo']:.3f}, {t['tr_hi']:.3f}]")
    if "TR_UtoG" in summary:
        t = summary["TR_UtoG"]
        print(f"TransferRate U->G ({t['metric']}): {t['tr_mean']:.3f} "
              f"[{t['tr_lo']:.3f}, {t['tr_hi']:.3f}]")
    if "asymmetry" in summary:
        print(f"Asymmetry Δ = TR(G->U) - TR(U->G) = {summary['asymmetry']:.3f}")
    if "controls" in summary:
        print("\n[Controls]")
        for k, v in summary["controls"].items():
            print(f"  {k:32s} {fmt(v)}")
    if "placement_cross" in summary:
        print("\n[RQ4 placement — cross-task primary metric]")
        for k, v in summary["placement_cross"].items():
            print(f"  {k:20s} {fmt(v)}")
    if "datasize_cross" in summary:
        print("\n[Data-size curve — cross-task primary metric]")
        for k, v in summary["datasize_cross"].items():
            print(f"  {k:20s} {fmt(v)}")
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
