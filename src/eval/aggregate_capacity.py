# RQ6 — constant-budget capacity allocation between BAGEL's two MoT experts.
#
# Why this experiment carries the paper's central claim. The placement ablation (Table 4) shows
# that adapting the generation expert ALONE transfers nothing, which a reviewer can dismiss as a
# definition: knowledge that never touches the shared parameters obviously cannot appear on the
# other side. The capacity sweep asks the non-definitional question. Here BOTH experts are always
# adaptable and the TOTAL adapter budget is fixed (r_und + r_gen = 32, identical trainable
# parameter count at every point, asserted in the trainer); only the split changes.
#
# The sweep alone cannot decide between the two hypotheses it is meant to separate, so three
# quantities are reported side by side and the reading follows from their pattern, not from the
# cross-task curve on its own:
#
#   H_silo  "the private expert HIDES the concept": the generation objective prefers the private
#           store whenever one exists, so as capacity moves there the model keeps learning its own
#           task while exporting less. Signature: DIRECT roughly flat, CROSS falling, EXPORT
#           EFFICIENCY falling.
#   H_rend  "the private expert cannot HOLD the concept": it contributes rendering capacity only,
#           and concept knowledge has to live in the shared expert for either task. Signature:
#           DIRECT and CROSS falling together, EXPORT EFFICIENCY roughly constant.
#
#   * the DIRECT task at every allocation, which is what distinguishes the two.
#   * EXPORT EFFICIENCY = (cross − floor) / (direct − floor): of what the trained direction actually
#     learned, how much reached the other side. Left blank when the direct task is within 0.15 of
#     its floor, where the ratio is noise over noise.
#   * the und-only rank control (r_gen = 0, r_und in {4,8,16,24,32}; total budget deliberately NOT
#     fixed). Along the sweep the text expert loses rank exactly as the generation expert gains it,
#     so a falling curve is otherwise confounded with text-side starvation. Comparing (r_und, r_gen)
#     against r_und alone says whether bolting a private branch alongside a given shared rank helps,
#     hurts, or does nothing.
#
#   python -m src.eval.aggregate_capacity --res results/capacity --out results/capacity/summary.json

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from src.eval.metrics import bootstrap_ci   # noqa: E402

# the primary metric on each side, matching the main experiment
PRIMARY = {"und": "naming_4way", "gen": "top1_hit_rate"}
SIDE_KEY = {"und": "understanding", "gen": "generation"}
CROSS_OF = {"gen": "und", "und": "gen"}          # inject direction -> cross-eval side
ALLOC = [(32, 0), (24, 8), (16, 16), (8, 24), (0, 32)]
UND_ONLY = [4, 8, 16, 24]
# shared rank pinned at 32, private branch grown to 2x/4x it: shared capacity constant by
# construction, so any move in cross-task transfer is caused by the private branch alone
GEN_EXCESS = [(32, 64), (32, 128)]


def load(path):
    if not (os.path.exists(path) and os.path.getsize(path) > 0):
        return None
    with open(path) as f:
        return json.load(f)


def col(res, side, names=None):
    """per-concept metric values for one eval file, ordered by `names` when given."""
    pc = (res or {}).get(SIDE_KEY[side], {})
    keys = names if names is not None else sorted(pc)
    return [pc[k][PRIMARY[side]] for k in keys if k in pc]


def block(vals, seed=0):
    if not vals:
        return None
    m, lo, hi = bootstrap_ci(vals, seed=seed)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}


def spearman(x, y):
    """Rank correlation without scipy (ties averaged)."""
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v), float)
        r[order] = np.arange(len(v), dtype=float)
        # average ties
        v = np.asarray(v, float)
        for u in np.unique(v):
            m = v == u
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def paired_diff(a_vals, b_vals, seed=0, n_boot=8000):
    """Bootstrap CI for the mean per-concept difference (a − b).

    Every condition is evaluated on the SAME eight concepts, so the informative comparison is the
    paired difference, not the overlap of two marginal CIs. Concept-level variance is large and
    largely shared between conditions (some concepts are simply harder), so pairing removes most of
    it: two conditions whose marginal CIs overlap can still differ with a difference CI that excludes
    zero. Resampling is over concepts, with both conditions' values taken from the same resampled
    concept.
    """
    a, b = np.asarray(a_vals, float), np.asarray(b_vals, float)
    if a.size == 0 or a.size != b.size:
        return None
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return {"mean_diff": float(d.mean()),
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "excludes_zero": bool(np.percentile(boots, 2.5) > 0 or np.percentile(boots, 97.5) < 0),
            "n": int(d.size)}


def trend_ci(shares, per_concept_curves, seed=0, n_boot=4000):
    """Bootstrap the concept population and recompute the allocation-level Spearman each time.

    `per_concept_curves` is a list (one per allocation) of equal-length per-concept value lists,
    aligned by concept. Resampling concepts (not allocations) is the right unit: the allocations
    are the fixed design, the concepts are the sample.
    """
    curves = np.asarray(per_concept_curves, float)          # (n_alloc, n_concept)
    if curves.ndim != 2 or curves.shape[1] < 3:
        return None
    rng = np.random.default_rng(seed)
    n = curves.shape[1]
    point = spearman(shares, curves.mean(axis=1))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(spearman(shares, curves[:, idx].mean(axis=1)))
    boots = np.asarray([b for b in boots if not np.isnan(b)])
    if boots.size == 0 or np.isnan(point):
        # every resample gave a constant curve, so the rank correlation is undefined. This is the
        # expected outcome for the U-inject DIRECT column, which sits at 1.000 for every allocation
        # with r_und > 0 — a saturated task carries no trend to measure.
        return {"spearman": None, "lo": None, "hi": None, "frac_negative": None,
                "note": "undefined: curve is constant (saturated or degenerate)"}
    return {"spearman": point,
            "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)),
            "frac_negative": float((boots < 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(REPO, "results", "capacity"))
    ap.add_argument("--main_res", default=os.path.join(REPO, "results", "main"),
                    help="for the C0 zero-shot floor and the placement-ablation cross-check")
    ap.add_argument("--group", default="g0", choices=["g0", "g1"],
                    help="which concept group to aggregate; g1 is the independent replication "
                         "on 8 different concepts, run on the cluster")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    G = args.group
    out = args.out or os.path.join(args.res, f"summary_capacity_{G}.json")
    fig = args.fig or os.path.join(REPO, "results", "figures", f"fig_capacity_{G}.png")

    # concept order: whatever group 0 is, taken from the first available eval file
    probe = None
    for d, (ru, rg) in [("gen", ALLOC[0]), ("und", ALLOC[0])]:
        probe = probe or load(f"{args.res}/cap_{G}_{d}_u{ru}g{rg}r32_eval_{CROSS_OF[d]}.json")
    if probe is None:
        print(f"[capacity] no eval files yet under {args.res}")
        return
    names = probe["names"]

    # C0 floor restricted to group 0 (the 24-concept C0 file covers all groups)
    zero = {}
    for side in ("und", "gen"):
        c0 = load(f"{args.main_res}/C0_{side}.json")
        zero[side] = block(col(c0, side, names)) if c0 else None

    summary = {"names": names, "alloc": [list(a) for a in ALLOC], "zero": zero,
               "budget_note": "r_und + r_gen = 32 at every sweep point; trainable LoRA params "
                              "= 2,523,136 x 32 = 80.74M, identical across allocations",
               "sweep": {}, "und_only_control": {}, "trend": {}}

    for d in ("gen", "und"):
        cs, ds = CROSS_OF[d], d          # cross side / direct side
        rows, cross_curves, direct_curves, shares = {}, [], [], []
        for ru, rg in ALLOC:
            tag = f"{d}_u{ru}g{rg}r32"
            cross = load(f"{args.res}/cap_{G}_{tag}_eval_{cs}.json")
            direct = load(f"{args.res}/cap_{G}_{tag}_eval_{ds}.json")
            if cross is None:
                continue
            cvals = col(cross, cs, names)
            dvals = col(direct, ds, names) if direct else []
            row = {"r_und": ru, "r_gen": rg, "gen_share": rg / 32.0,
                   "cross": block(cvals), "direct": block(dvals) if dvals else None,
                   "cross_metric": PRIMARY[cs], "direct_metric": PRIMARY[ds]}
            # Export efficiency: of what the trained direction actually learned, how much shows up
            # on the other side? This is the quantity that separates "the private expert HIDES the
            # concept" from "the private expert cannot HOLD the concept". A silo would show falling
            # efficiency as capacity moves to the private branch (learns well, exports less); a
            # renderer-only private branch shows roughly constant efficiency with both terms
            # falling together. Both are floor-corrected so the ratio is of learned signal, not of
            # raw accuracy, and it is left None when the direct task is at its floor (the ratio is
            # meaningless when the denominator is noise).
            zc, zd = (zero[cs] or {}).get("mean"), (zero[ds] or {}).get("mean")
            if dvals and zc is not None and zd is not None:
                num = block(cvals)["mean"] - zc
                den = block(dvals)["mean"] - zd
                row["export_efficiency"] = round(num / den, 3) if den > 0.15 else None
                row["direct_above_floor"] = round(den, 3)
            # TransferRate against this direction's own zero floor and its best direct bound
            rows[f"u{ru}g{rg}"] = row
            if len(cvals) == len(names):
                cross_curves.append(cvals)
                direct_curves.append(dvals if len(dvals) == len(names) else [np.nan] * len(names))
                shares.append(rg / 32.0)
        summary["sweep"][d] = rows
        if len(shares) >= 3:
            summary["trend"][f"{d}_cross"] = trend_ci(shares, cross_curves)
            if not np.isnan(np.asarray(direct_curves, float)).any():
                summary["trend"][f"{d}_direct"] = trend_ci(shares, direct_curves)

    # excess-private-capacity contrast: shared rank fixed at 32, generation expert grown
    for ru, rg in GEN_EXCESS:
        tag = f"gen_u{ru}g{rg}r{ru+rg}"
        cross = load(f"{args.res}/cap_{G}_{tag}_eval_und.json")
        direct = load(f"{args.res}/cap_{G}_{tag}_eval_gen.json")
        if cross is None:
            continue
        cv, dv = col(cross, "und", names), (col(direct, "gen", names) if direct else [])
        rec = {"r_und": ru, "r_gen": rg, "cross": block(cv),
               "direct": block(dv) if dv else None}
        if dv and zero["und"] and zero["gen"]:
            den = block(dv)["mean"] - zero["gen"]["mean"]
            rec["export_efficiency"] = (round((block(cv)["mean"] - zero["und"]["mean"]) / den, 3)
                                        if den > 0.15 else None)
        # paired against the (32,0) baseline: same concepts, same shared rank, so the difference
        # isolates the private branch. This is the test the marginal CIs cannot do.
        base_c = load(f"{args.res}/cap_{G}_gen_u32g0r32_eval_und.json")
        base_d = load(f"{args.res}/cap_{G}_gen_u32g0r32_eval_gen.json")
        if base_c:
            rec["cross_vs_base"] = paired_diff(cv, col(base_c, "und", names))
        if dv and base_d:
            rec["direct_vs_base"] = paired_diff(dv, col(base_d, "gen", names))
        summary.setdefault("gen_excess", {})[f"u{ru}g{rg}"] = rec

    # und-only rank control (G-inject only): does the text expert alone still transfer at low rank?
    for ru in UND_ONLY + [32]:
        tot = 32 if ru == 32 else ru
        tag = f"gen_u{ru}g0r{tot}"
        cross = load(f"{args.res}/cap_{G}_{tag}_eval_und.json")
        direct = load(f"{args.res}/cap_{G}_{tag}_eval_gen.json")
        if cross is None:
            continue
        cv = col(cross, "und", names)
        dv = col(direct, "gen", names) if direct else []
        rec = {"r_und": ru, "total_budget": tot,
               "cross": block(cv), "direct": block(dv) if dv else None}
        if dv and zero["und"] and zero["gen"]:
            den = block(dv)["mean"] - zero["gen"]["mean"]
            rec["export_efficiency"] = (round((block(cv)["mean"] - zero["und"]["mean"]) / den, 3)
                                        if den > 0.15 else None)
        summary["und_only_control"][f"r_und={ru}"] = rec

    # paired matched-shared-rank differences: (r_und, r_gen) minus (r_und, 0), same concepts.
    # Pairing matters here — the marginal means suggested no consistent sign, and only a paired CI
    # can say whether any individual contrast is resolvable at all.
    summary["matched_rank"] = {}
    for ru, rg in ALLOC:
        if rg == 0:
            continue
        with_c = load(f"{args.res}/cap_{G}_gen_u{ru}g{rg}r32_eval_und.json")
        with_d = load(f"{args.res}/cap_{G}_gen_u{ru}g{rg}r32_eval_gen.json")
        alone_c = load(f"{args.res}/cap_{G}_gen_u{ru}g0r{ru}_eval_und.json")
        alone_d = load(f"{args.res}/cap_{G}_gen_u{ru}g0r{ru}_eval_gen.json")
        if ru == 32:                       # the r_und=32 "alone" run is the sweep's own top row
            alone_c = load(f"{args.res}/cap_{G}_gen_u32g0r32_eval_und.json")
            alone_d = load(f"{args.res}/cap_{G}_gen_u32g0r32_eval_gen.json")
        rec = {}
        if with_c and alone_c:
            rec["cross"] = paired_diff(col(with_c, "und", names), col(alone_c, "und", names))
        if with_d and alone_d:
            rec["direct"] = paired_diff(col(with_d, "gen", names), col(alone_d, "gen", names))
        if rec:
            summary["matched_rank"][f"r_und={ru}"] = rec

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(summary, open(out, "w"), indent=2)

    # ---- report ---------------------------------------------------------------
    def f(b):
        return f"{b['mean']:.3f} [{b['lo']:.3f},{b['hi']:.3f}]" if b else "     -        "
    print("\n=========== RQ6: constant-budget capacity allocation (group of 8) ===========")
    print(f"zero-shot floor: und {f(zero['und'])}  gen {f(zero['gen'])}")
    for d in ("gen", "und"):
        rows = summary["sweep"].get(d, {})
        if not rows:
            continue
        cs = CROSS_OF[d]
        print(f"\n[{d.upper()}-inject]  budget r_und+r_gen=32   "
              f"cross={PRIMARY[cs]} ({cs})   direct={PRIMARY[d]} ({d})")
        print(f"  {'r_und':>5} {'r_gen':>5} {'gen share':>10}   {'CROSS':^22} {'DIRECT':^22} "
              f"{'export eff.':>11}")
        for k, r in rows.items():
            ee = r.get("export_efficiency")
            print(f"  {r['r_und']:>5} {r['r_gen']:>5} {r['gen_share']:>10.2f}   "
                  f"{f(r['cross']):^22} {f(r['direct']):^22} "
                  f"{(f'{ee:.2f}' if ee is not None else '-'):>11}")
        t = summary["trend"].get(f"{d}_cross")
        if t and t.get("spearman") is None:
            print(f"  trend(cross vs gen share): {t['note']}")
            t = None
        if t:
            print(f"  trend(cross vs gen share): Spearman {t['spearman']:+.2f} "
                  f"[{t['lo']:+.2f},{t['hi']:+.2f}], P(negative)={t['frac_negative']:.3f}")
        t = summary["trend"].get(f"{d}_direct")
        if t and t.get("spearman") is None:
            print(f"  trend(direct vs gen share): {t['note']}")
            t = None
        if t:
            print(f"  trend(direct vs gen share): Spearman {t['spearman']:+.2f} "
                  f"[{t['lo']:+.2f},{t['hi']:+.2f}], P(negative)={t['frac_negative']:.3f}")
    if summary.get("gen_excess"):
        base = summary["sweep"].get("gen", {}).get("u32g0")
        print("\n[contrast] shared rank pinned at r_und=32; ONLY the private branch grows")
        print(f"  {'r_gen':>5} {'total':>6}   {'CROSS naming_4way':^22} {'DIRECT top1':^22} "
              f"{'export eff.':>11}")
        if base:
            bee = base.get("export_efficiency")
            print(f"  {0:>5} {32:>6}   {f(base['cross']):^22} {f(base['direct']):^22} "
                  f"{(f'{bee:.2f}' if bee is not None else '-'):>11}   <- baseline")
        for k, r in summary["gen_excess"].items():
            ee = r.get("export_efficiency")
            print(f"  {r['r_gen']:>5} {r['r_und']+r['r_gen']:>6}   {f(r['cross']):^22} "
                  f"{f(r['direct']):^22} {(f'{ee:.2f}' if ee is not None else '-'):>11}")
        print("  paired vs the r_gen=0 baseline (same 8 concepts):")
        for k, r in summary["gen_excess"].items():
            for lbl, key in (("cross", "cross_vs_base"), ("direct", "direct_vs_base")):
                pd = r.get(key)
                if pd:
                    star = " *" if pd["excludes_zero"] else ""
                    print(f"    r_gen={r['r_gen']:<4} Δ{lbl:<7} {pd['mean_diff']:+.3f} "
                          f"[{pd['lo']:+.3f},{pd['hi']:+.3f}]{star}")

    if summary["und_only_control"]:
        print("\n[control] G-inject, text expert ONLY (r_gen = 0, budget not held fixed)")
        print(f"  {'r_und':>5} {'params':>9}   {'CROSS naming_4way':^22} {'DIRECT top1':^22} "
              f"{'export eff.':>11}")
        for k, r in summary["und_only_control"].items():
            ee = r.get("export_efficiency")
            print(f"  {r['r_und']:>5} {r['r_und']*2523136/1e6:>7.1f}M   "
                  f"{f(r['cross']):^22} {f(r['direct']):^22} "
                  f"{(f'{ee:.2f}' if ee is not None else '-'):>11}")
        # the comparison the control exists for: same shared rank, with vs without a private
        # generation branch bolted on alongside it
        print("\n[control] matched shared rank, private branch present vs absent (G-inject)")
        print("          paired over the same 8 concepts; * = difference CI excludes 0")
        for ru, rg in ALLOC:
            if rg == 0:
                continue
            a = summary["sweep"].get("gen", {}).get(f"u{ru}g{rg}")
            b = summary["und_only_control"].get(f"r_und={ru}")
            if not (a and b and a.get("direct") and b.get("direct")):
                continue
            pc = summary.get("matched_rank", {}).get(f"r_und={ru}", {}).get("cross")
            pdd = summary.get("matched_rank", {}).get(f"r_und={ru}", {}).get("direct")
            fmt = lambda q: (f"{q['mean_diff']:+.3f} [{q['lo']:+.3f},{q['hi']:+.3f}]"
                             f"{' *' if q['excludes_zero'] else ''}") if q else "-"
            print(f"  r_und={ru:>2} +r_gen={rg:<3} cross {b['cross']['mean']:.3f} -> "
                  f"{a['cross']['mean']:.3f}   Δcross {fmt(pc):<26} Δdirect {fmt(pdd)}")
    print(f"\n-> {out}")

    try:
        make_fig(summary, fig)
        print(f"-> {fig}")
    except Exception as e:                                    # figure is optional
        print(f"[capacity] figure skipped: {e}")


def make_fig(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = {"cross": "#2a78d6", "direct": "#eb6834", "ctrl": "#1baf7a"}
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.9))
    # panel (c) is the one that discriminates the two hypotheses: a private store that HIDES the
    # concept makes export efficiency fall, a private branch that merely renders leaves it flat
    # while both raw curves fall together.
    for ax, d in zip(axes[:2], ("gen", "und")):
        rows = list(summary["sweep"].get(d, {}).values())
        if not rows:
            ax.set_visible(False)
            continue
        # In the U-inject direction the generation expert receives no tokens, so the (0,32) point has
        # no trainable parameter that any gradient reaches: it is a validity check, not an allocation.
        # It is drawn detached and hollow so the trend line is not read through it.
        degen = (d == "und")
        body = rows[:-1] if (degen and rows[-1]["gen_share"] == 1.0) else rows
        tail = rows[-1] if body is not rows else None
        x = [r["gen_share"] for r in body]
        for kind in ("cross", "direct"):
            ys = [r[kind]["mean"] if r[kind] else np.nan for r in body]
            lo = [r[kind]["mean"] - r[kind]["lo"] if r[kind] else 0 for r in body]
            hi = [r[kind]["hi"] - r[kind]["mean"] if r[kind] else 0 for r in body]
            lbl = ("cross-task (transfer)" if kind == "cross" else "direct task (sanity)")
            ax.errorbar(x, ys, yerr=[lo, hi], marker="o" if kind == "cross" else "s",
                        color=C[kind], capsize=3, lw=1.8, ms=6, label=lbl)
            if tail and tail[kind]:
                ax.plot([1.0], [tail[kind]["mean"]], marker="o" if kind == "cross" else "s",
                        mfc="white", mec=C[kind], ms=7, ls="none")
        if tail:
            ax.annotate("no gradient\nreaches the adapter", xy=(1.0, 0.12), xytext=(0.62, 0.30),
                        fontsize=7.5, color="0.35", ha="left",
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.8))
        zs = summary["zero"][CROSS_OF[d]]
        if zs:
            ax.axhline(zs["mean"], color="0.55", ls=":", lw=1.2)
            ax.text(0.02, zs["mean"] + 0.02, "chance (cross)", color="0.4", fontsize=8)
        ax.set_xlabel("share of the fixed adapter budget given to the generation expert\n"
                      r"$r_{gen}/(r_{und}+r_{gen})$", fontsize=9)
        ax.set_title(f"{'G-inject (train generation)' if d == 'gen' else 'U-inject (train understanding)'}",
                     fontsize=10)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("accuracy")

    ax = axes[2]
    rows = [r for r in summary["sweep"].get("gen", {}).values()
            if r.get("export_efficiency") is not None]
    if rows:
        ax.plot([r["gen_share"] for r in rows], [r["export_efficiency"] for r in rows],
                marker="D", color="#7a4fbf", lw=1.8, ms=6, label="G-inject, constant budget")
    ctrl = [r for r in summary["und_only_control"].values()
            if r.get("export_efficiency") is not None]
    if ctrl:
        ax.plot([0.0] * len(ctrl), [r["export_efficiency"] for r in ctrl],
                ls="none", marker="x", color=C["ctrl"], ms=7,
                label="text expert alone (varying rank)")
    ax.set_ylim(0, 1.25)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share of the fixed adapter budget given to the generation expert", fontsize=9)
    ax.set_ylabel("export efficiency  (cross − floor)/(direct − floor)")
    ax.set_title("How much of what was learned reached the other task", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Constant total adapter budget (80.74 M at every point); only the split between "
                 "the two MoT experts changes", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
