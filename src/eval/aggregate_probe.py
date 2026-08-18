# Does semantic-address retrieval predict what a configuration transfers?
#
# One scatter, one control scatter, one number. For every adapter we trained on group 0 -- across
# injection side, adapter placement, constant-budget capacity split, data size, and semantic
# anchoring -- we have three quantities:
#
#   SAR      did the concept's NAME end up at the concept's address in the frozen model's shared
#            semantic code (src/eval/probe_address.py)
#   cross    accuracy on the task that was NOT trained
#   direct   accuracy on the task that WAS trained
#
# The thesis predicts SAR tracks cross and not direct. That is a falsifiable claim about ~50
# configurations spanning every lever in the paper, and it is what makes "only the semantic path
# transfers" a measurement rather than an interpretation.
#
#   python -m src.eval.aggregate_probe
import argparse
import glob
import json
import os

import numpy as np

UND_METRIC = "naming_4way"
GEN_METRIC = "top1_hit_rate"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def col(block, metric):
    if not block:
        return []
    return [block[k][metric] for k in sorted(block)
            if block[k].get(metric) is not None and block[k][metric] == block[k][metric]]


def eval_paths(tag):
    """(und_json, gen_json, trained_direction) for a checkpoint dir name."""
    M, C, R, A = "results/main", "results/capacity", "results/recipe", "results/anchor"
    if tag == "base":
        return f"{M}/C0_und.json", f"{M}/C0_gen.json", None
    if tag.startswith("cap_g0_"):
        d = "gen" if "_gen_" in tag else "und"
        return f"{C}/{tag}_eval_und.json", f"{C}/{tag}_eval_gen.json", d
    if tag.startswith("sub_g0_"):
        d = "gen" if "_gen_" in tag else "und"
        return f"{M}/{tag}_eval_und.json", f"{M}/{tag}_eval_gen.json", d
    if tag.startswith("r_g0_"):
        t = tag[len("r_g0_"):]
        d = {"g": "gen", "u": "und", "j": "joint", "o": "und"}[t[0]]
        return f"{R}/r_{t}_eval_und.json", f"{R}/r_{t}_eval_gen.json", d
    if tag.startswith("a_"):
        t = tag[2:]
        d = "gen" if t.startswith("gen") else "und"
        return f"{A}/a_{t}_eval_und.json", f"{A}/a_{t}_eval_gen.json", d
    if tag.startswith("m_g0_"):
        t = tag[len("m_g0_"):]
        d = "gen" if t.startswith("gen") or t.startswith("hyb") else "und"
        return None, f"results/method/m_{t}_eval_gen.json", d
    # placement / datasize / main / controls: ckpt g0_<dir>_<variant> -> plc_ or ds_ or bare
    if tag.startswith(("g0_", "g1_", "g2_")):
        g, rest = tag[:2], tag[3:]
        d = "gen" if rest.startswith("gen") else ("und" if rest.startswith("und") else "text")
        variant = rest.split("_", 1)[1] if "_" in rest else "both"
        if variant in ("gen", "und", "attn", "both") and not rest.startswith(("shuf", "text")):
            stem = f"plc_{g}_{d}_{variant}" if variant != "both" or True else None
            # the main-matrix runs and the placement ablation's `both` cell are the same weights but
            # were written by different stages; prefer whichever file exists
            for stem in (f"plc_{g}_{d}_{variant}", f"{g}_{d}"):
                if os.path.exists(f"{M}/{stem}_eval_und.json"):
                    return f"{M}/{stem}_eval_und.json", f"{M}/{stem}_eval_gen.json", d
            return None, None, d
        if variant.startswith("n"):
            n = variant.split("_")[0]
            return (f"{M}/ds_{g}_{d}_{n}_eval_und.json", f"{M}/ds_{g}_{d}_{n}_eval_gen.json", d)
        stem = f"{g}_{rest.split('_')[0]}"
        return f"{M}/{stem}_eval_und.json", f"{M}/{stem}_eval_gen.json", d
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="results/probe")
    ap.add_argument("--out", default="results/probe/summary_probe.json")
    ap.add_argument("--fig", default="results/probe/fig_sar.png")
    args = ap.parse_args()

    fam = load(f"{args.probe}/families.json") or {}

    def family_of(tag):
        """Classify by tag prefix, not by the families.json snapshot.

        That file is written when the sweep runs, so adapters trained afterwards fall through to
        "?" — and for the anchor runs that is not cosmetic: an intervention that optimises the
        predictor must never be counted in the observational fit. Prefix classification cannot go
        stale.
        """
        if tag.startswith("a_"):
            return "anchor"
        return fam.get(tag, "?")
    rows = []
    for p in sorted(glob.glob(f"{args.probe}/sar_*.json")):
        tag = os.path.basename(p)[len("sar_"):-len(".json")]
        sar = load(p)
        und_p, gen_p, d = eval_paths(tag)
        und = (load(und_p) or {}).get("understanding", {}) if und_p else {}
        gen = (load(gen_p) or {}).get("generation", {}) if gen_p else {}
        u, g = col(und, UND_METRIC), col(gen, GEN_METRIC)
        if not u and not g:
            continue
        u_m = float(np.mean(u)) if u else None
        g_m = float(np.mean(g)) if g else None
        if d == "gen":
            direct, cross = g_m, u_m
        elif d == "und":
            direct, cross = u_m, g_m
        else:
            direct = cross = None            # base, text-only, joint: no single-direction reading
        rows.append({"tag": tag, "family": family_of(tag), "direction": d,
                     "sar_frozen": sar["SAR_frozen"]["top1"],
                     "sar_frozen_mrr": sar["SAR_frozen"]["mrr"],
                     "sar_heldout_template": sar.get("SAR_frozen_heldout_template", {}).get("mrr"),
                     "sar_self": sar["SAR_self"]["top1"],
                     "und_naming": u_m, "gen_identity": g_m,
                     "direct": direct, "cross": cross})

    usable = [r for r in rows if r["cross"] is not None and r["direct"] is not None]
    print(f"{len(rows)} adapters probed, {len(usable)} with a direct/cross reading\n")
    print(f"{'tag':<30}{'fam':<10}{'dir':<6}{'SARmrr':>8}{'held':>7}{'direct':>8}{'cross':>8}")
    print("-" * 79)
    for r in sorted(usable, key=lambda r: -r["sar_frozen_mrr"]):
        h = r["sar_heldout_template"]
        print(f"{r['tag'][:29]:<30}{r['family'][:9]:<10}{str(r['direction']):<6}"
              f"{r['sar_frozen_mrr']:>8.3f}{(h if h is not None else float('nan')):>7.3f}"
              f"{r['direct']:>8.3f}{r['cross']:>8.3f}")

    # The anchor runs are an INTERVENTION on the predictor, not an observation of it: SA optimises
    # SAR directly. Including them in a correlation would be scoring a metric on points chosen to
    # saturate it. The observational fit is therefore computed on everything else, and the anchor
    # points are reported separately as the causal test that the fit does not survive.
    observed = [r for r in usable if r["family"] != "anchor"]
    intervened = [r for r in usable if r["family"] == "anchor"]

    out = {"rows": rows, "n_observed": len(observed), "n_intervened": len(intervened)}
    if len(observed) >= 6:
        from scipy import stats
        x = np.array([r["sar_frozen_mrr"] for r in observed])
        for target in ("cross", "direct"):
            y = np.array([r[target] for r in observed])
            sp = stats.spearmanr(x, y)
            pe = stats.pearsonr(x, y)
            out[f"sar_vs_{target}"] = {"spearman": float(sp.statistic),
                                       "spearman_p": float(sp.pvalue),
                                       "pearson": float(pe.statistic),
                                       "pearson_p": float(pe.pvalue), "n": len(observed)}
            print(f"\nSAR(mrr) vs {target:<7} spearman {sp.statistic:+.3f} (p={sp.pvalue:.1e})  "
                  f"pearson {pe.statistic:+.3f} (p={pe.pvalue:.1e})  n={len(observed)}")
        # the dissociation, stated as one number: how much better SAR explains cross than direct
        out["dissociation"] = {
            "spearman_cross": out["sar_vs_cross"]["spearman"],
            "spearman_direct": out["sar_vs_direct"]["spearman"],
            "gap": out["sar_vs_cross"]["spearman"] - out["sar_vs_direct"]["spearman"]}

        # within-direction correlations too: the pooled one could be driven by the two directions
        # having different means rather than by a relationship inside either
        for d in ("gen", "und"):
            sub = [r for r in observed if r["direction"] == d]
            if len(sub) >= 5:
                xs = np.array([r["sar_frozen_mrr"] for r in sub])
                ys = np.array([r["cross"] for r in sub])
                sp = stats.spearmanr(xs, ys)
                out[f"sar_vs_cross_{d}"] = {"spearman": float(sp.statistic),
                                            "p": float(sp.pvalue), "n": len(sub)}
                print(f"  within {d}-injection: spearman {sp.statistic:+.3f} "
                      f"(p={sp.pvalue:.2f}, n={len(sub)})")

        # what the fit predicts for a SAR of 1.0, against what the intervention actually delivered
        if intervened:
            xo = np.array([r["sar_frozen_mrr"] for r in observed])
            yo = np.array([r["cross"] for r in observed])
            slope, icept = np.polyfit(xo, yo, 1)
            # Quoting a fitted value at MRR = 1.0 would be a linear extrapolation past the accuracy
            # ceiling and past the observed range, so the comparison is stated as a slope instead:
            # over the configurations we observed, this much more SAR came with this much more
            # transfer. SA buys the SAR and none of the transfer.
            print(f"\nintervention check -- observed slope: +0.10 SAR(mrr) accompanies "
                  f"{slope * 0.10:+.3f} cross accuracy across {len(observed)} configurations")
            out["observed_slope_per_mrr"] = float(slope)
            out["intervention"] = []
            for r in intervened:
                base = {"gen": "g0_gen_both", "und": "g0_und_both"}[r["direction"]]
                b = next((q for q in observed if q["tag"] == base), None)
                rec = {"tag": r["tag"], "sar": r["sar_frozen_mrr"], "cross": r["cross"],
                       "baseline_tag": base,
                       "baseline_sar": b["sar_frozen_mrr"] if b else None,
                       "baseline_cross": b["cross"] if b else None}
                out["intervention"].append(rec)
                bc = f"{rec['baseline_cross']:.3f}" if b else "  --"
                bs = f"{rec['baseline_sar']:.3f}" if b else "  --"
                d_sar = rec["sar"] - (rec["baseline_sar"] or 0)
                print(f"  {r['tag']:<20} SAR {bs} -> {rec['sar']:.3f} ({d_sar:+.3f}) | "
                      f"cross {bc} -> {r['cross']:.3f} "
                      f"({r['cross'] - (rec['baseline_cross'] or 0):+.3f})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)

    if len(observed) >= 6:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"capacity": "#4C72B0", "recipe": "#DD8452",
                  "substrate": "#55A868", "main": "#8172B3", "method": "#937860"}
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
        xo = np.array([r["sar_frozen_mrr"] for r in observed])
        for ax, target, title in zip(axes, ("cross", "direct"),
                                     ("cross-task accuracy (the other task)",
                                      "direct-task accuracy (the trained task)")):
            for f in sorted({r["family"] for r in observed}):
                pts = [r for r in observed if r["family"] == f]
                ax.scatter([r["sar_frozen_mrr"] for r in pts], [r[target] for r in pts],
                           s=42, alpha=0.85, label=f, color=colors.get(f, "#777777"),
                           edgecolor="white", linewidth=0.6)
            yo = np.array([r[target] for r in observed])
            sl, ic = np.polyfit(xo, yo, 1)
            xs = np.linspace(xo.min(), 1.02, 200)
            ys = sl * xs + ic
            # the fit is only meaningful inside the observed range; past it we still draw it, to
            # show where the intervention points would have to land, but clipped at the accuracy
            # ceiling so the axis never implies an accuracy above 1
            ax.plot(xs[ys <= 1.0], ys[ys <= 1.0], color="#444444", lw=1, ls="--", alpha=0.7,
                    zorder=0)
            ax.set_ylim(-0.05, 1.06)
            # the intervention: SA forces the x axis to 1.0 and the y axis does not follow
            if intervened:
                ax.scatter([r["sar_frozen_mrr"] for r in intervened],
                           [r[target] for r in intervened], s=110, marker="X",
                           color="#C44E52", edgecolor="black", linewidth=0.8, zorder=5,
                           label="semantic anchoring (intervention)")
            rho = out[f"sar_vs_{target}"]["spearman"]
            ax.set_title(f"{title}\nSpearman {rho:+.2f} over {len(observed)} configurations",
                         fontsize=10)
            ax.set_xlabel("semantic-address retrieval (MRR)")
            ax.grid(alpha=0.25, linewidth=0.5)
        axes[0].set_ylabel("accuracy")
        axes[0].legend(fontsize=7, loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(args.fig, dpi=170)
        print(f"wrote {args.fig}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
