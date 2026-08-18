# Cheap-Side Injection (proposal §3.5): cost-quality frontier + generator preservation.
#
# Reads the method stage's outputs and produces Tab.4 and Fig.6.
#
# The comparison that matters is at MATCHED COMPUTE. The main experiment gave the understanding arm
# 3200 steps and the generation arm 480 (both derived from epochs x samples, and the und data has
# several QA pairs per image), so it cannot answer "which side is the better place to spend a fixed
# budget". This aggregation plots measured wall-clock on the x axis and identity fidelity on the y
# axis, one curve per injection side, so the frontier is read off directly.
#
#   python -m src.eval.aggregate_method
import argparse
import glob
import json
import os

import numpy as np

RES = "results/method"
CKPT = "data/exp/ckpt"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def identity_of(tag):
    """Mean 24-way retrieval hit rate over the injected group, with a bootstrap CI.

    The CI is essential rather than decorative: with 8 concepts per condition, several
    condition-vs-condition gaps that look decisive as point estimates are not resolvable, and
    reporting the bare mean invites reading a trend into sampling noise.
    """
    d = load(f"{RES}/m_{tag}_eval_gen.json")
    if not d:
        return None, None, None
    v = [x["top1_hit_rate"] for x in d["generation"].values()
         if x.get("top1_hit_rate") == x.get("top1_hit_rate")]
    if not v:
        return None, None, None
    from src.eval.metrics import bootstrap_ci
    m, lo, hi = bootstrap_ci(v, seed=0)
    return float(m), float(lo), float(hi)


def split_tag(raw):
    """Split a results filename stem into (group, condition).

    Group 0 files are named `m_<cond>_eval_gen.json` (the original matrix); the group-1
    replication writes `m_g1_<cond>_eval_gen.json`. Checkpoints are `m_<group>_<cond>`.
    """
    return ("g1", raw[3:]) if raw.startswith("g1_") else ("g0", raw)


def cost_of(group, cond):
    """Measured training wall-clock (s). Hybrids pay BOTH phases — that is the honest cost."""
    total, parts = 0.0, []
    if cond.startswith("hyb_"):
        u_steps = int(cond.split("_")[1].lstrip("u"))
        dirs = [f"m_{group}_und_s{u_steps}", f"m_{group}_{cond}"]
    else:
        dirs = [f"m_{group}_{cond}"]
    for d in dirs:
        m = load(f"{CKPT}/{d}/lora_meta.json")
        if not m or "cost" not in m:
            return None, []
        total += m["cost"]["train_seconds"]
        parts.append((d, m["cost"]["train_seconds"], m["cost"]["sec_per_step"],
                      m["cost"]["peak_mem_gb"]))
    return total, parts


def discover():
    return [os.path.basename(p)[2:-len("_eval_gen.json")]
            for p in sorted(glob.glob(f"{RES}/m_*_eval_gen.json"))]


def side_of(cond):
    if cond.startswith("gen_s"):
        return "G-side (standard)"
    if cond.startswith("und_s"):
        return "U-side (ours)"
    return "U-side + G polish (ours)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{RES}/summary_method.json")
    ap.add_argument("--fig", default=f"{RES}/fig5_frontier.png")
    args = ap.parse_args()

    rows, g1_rows = {}, {}
    for raw in discover():
        group, cond = split_tag(raw)
        (ident, ilo, ihi), (cost, parts) = identity_of(raw), cost_of(group, cond)
        pres = load(f"{RES}/preserve_{raw}.json")
        rec = load(f"{RES}/recontext_{raw}.json")
        target = rows if group == "g0" else g1_rows
        target[cond] = {
            "side": side_of(cond), "identity_top1": ident,
            "identity_lo": ilo, "identity_hi": ihi,
            "train_seconds": cost, "cost_parts": parts,
            "prompt_fidelity_clip_t": (pres or {}).get("prompt_fidelity_clip_t"),
            "generator_drift_dino": (pres or {}).get("drift_dino_sim"),
            "generator_drift_clip_i": (pres or {}).get("drift_clip_i"),
            "recontext_identity_sim": (rec or {}).get("mean_identity_sim"),
            "recontext_identity_top1": (rec or {}).get("mean_identity_top1"),
            "recontext_context_clip_t": (rec or {}).get("mean_context_clip_t"),
        }

    base_p = load(f"{RES}/preserve_base.json") or {}
    base_r = load(f"{RES}/recontext_base.json") or {}
    rows["base (no injection)"] = {
        "side": "base", "identity_top1": None, "identity_lo": None, "identity_hi": None,
        "train_seconds": 0.0, "cost_parts": [],
        "prompt_fidelity_clip_t": base_p.get("prompt_fidelity_clip_t"),
        "generator_drift_dino": 1.0 if base_p else None,   # the reference, by definition
        "generator_drift_clip_i": 1.0 if base_p else None,
        "recontext_identity_sim": base_r.get("mean_identity_sim"),
        "recontext_identity_top1": base_r.get("mean_identity_top1"),
        "recontext_context_clip_t": base_r.get("mean_context_clip_t"),
    }

    def f(x, w=8, p=3):
        return f"{x:{w}.{p}f}" if isinstance(x, float) else f"{'--':>{w}}"

    print("\n================ Tab.4  Cheap-Side Injection ================")
    print(f"{'condition':22s} {'cost(s)':>8s} {'identity':>8s} {'95% CI':>14s} "
          f"{'recon_id':>8s} {'recon_ctx':>9s} {'prompt_fid':>10s} {'gen_drift':>9s}")
    for tag, r in sorted(rows.items(), key=lambda kv: (kv[1]["side"], kv[1]["train_seconds"] or 0)):
        ci = (f"[{r['identity_lo']:.2f}, {r['identity_hi']:.2f}]"
              if r['identity_lo'] is not None else "--")
        print(f"{tag:22s} {f(r['train_seconds'], 8, 0)} {f(r['identity_top1'])} {ci:>14s} "
              f"{f(r['recontext_identity_top1'])} {f(r['recontext_context_clip_t'], 9)} "
              f"{f(r['prompt_fidelity_clip_t'], 10)} {f(r['generator_drift_dino'], 9)}")
    print("\nidentity   = 24-way DINOv2 retrieval hit rate on 'a photo of a {name}'")
    print("recon_id   = identity retained in 5 UNSEEN contexts; recon_ctx = CLIP-T to context probe")
    print("prompt_fid = CLIP-T on ordinary prompts (absolute generator quality)")
    print("gen_drift  = DINOv2 similarity to the BASE model's image, same prompt AND same seed")
    print("             (1.0 = generator behaviour untouched; lower = the generator moved)")

    if g1_rows:
        # Replication on a DISJOINT set of 8 concepts, so the ordering above is not a
        # single-concept-group artifact. Only the conditions the claim rests on were re-run.
        print("\n---- replication on concept group 1 (disjoint 8 concepts) ----")
        print(f"{'condition':22s} {'cost(s)':>8s} {'identity':>8s} {'95% CI':>14s}")
        for tag, r in sorted(g1_rows.items(), key=lambda kv: kv[1]["train_seconds"] or 0):
            ci = (f"[{r['identity_lo']:.2f}, {r['identity_hi']:.2f}]"
                  if r['identity_lo'] is not None else "--")
            print(f"{tag:22s} {f(r['train_seconds'], 8, 0)} {f(r['identity_top1'])} {ci:>14s}")

    make_fig6(rows, args.fig)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"g0": rows, "g1": g1_rows}, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


# palette slots 1-3, fixed order (see aggregate_rq5 for why the order is the safety mechanism)
STYLE = {"G-side (standard)": ("#2a78d6", "o"),
         "U-side (ours)": ("#eb6834", "s"),
         "U-side + G polish (ours)": ("#1baf7a", "^")}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8983"}


def make_fig6(rows, path):
    """Two panels, NEVER a second y-axis: (a) the cost-quality frontier, (b) collateral damage."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("fig skipped:", e)
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8))

    # ---- (a) identity vs measured wall-clock, WITH bootstrap CIs.
    # The error bars are not decoration: at 8 concepts per condition the CIs are wide enough that
    # the U-side arm has no resolvable budget trend, and drawing bare lines through these points
    # would invite exactly the over-reading we had to correct twice while writing this section.
    for side, (color, mk) in STYLE.items():
        pts = sorted([(r["train_seconds"], r["identity_top1"], r["identity_lo"], r["identity_hi"])
                      for t, r in rows.items()
                      if r["side"] == side and r["identity_top1"] is not None
                      and r["train_seconds"] is not None])
        if not pts:
            continue
        xs = [p[0] / 60.0 for p in pts]
        ys = [p[1] for p in pts]
        lo = [p[1] - p[2] for p in pts]
        hi = [p[3] - p[1] for p in pts]
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt=mk + "-", color=color, ms=8, lw=2,
                     capsize=4, elinewidth=1.2, ecolor=color, label=side,
                     markeredgecolor="white", markeredgewidth=1.1, zorder=3)
    ax1.set_xlabel("measured training wall-clock (min, 1×A800)", fontsize=9, color=INK["primary"])
    ax1.set_ylabel("generation identity  (24-way retrieval hit rate)", fontsize=9,
                   color=INK["primary"])
    ax1.set_title("(a) cost–quality frontier", fontsize=10, color=INK["primary"], loc="left")
    ax1.legend(frameon=False, fontsize=8, labelcolor=INK["primary"])

    # ---- (b) generator preservation: how much the generator moved
    labels, vals, colors = [], [], []
    for t, r in sorted(rows.items(), key=lambda kv: -(kv[1]["generator_drift_dino"] or 0)):
        if r["generator_drift_dino"] is None:
            continue
        labels.append(t)
        vals.append(r["generator_drift_dino"])
        colors.append("#8a8983" if r["side"] == "base" else STYLE[r["side"]][0])
    if vals:
        y = np.arange(len(vals))
        ax2.barh(y, vals, color=colors, height=0.62, zorder=3)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8, color=INK["secondary"])
        ax2.invert_yaxis()
        ax2.set_xlim(0, 1.05)
        ax2.axvline(1.0, ls="--", lw=1.0, color=INK["muted"])
        ax2.text(1.0, -0.72, "generator untouched", ha="right", va="bottom", fontsize=8,
                 color=INK["secondary"])
        for yi, v in zip(y, vals):
            ax2.text(v - 0.015, yi, f"{v:.3f}", ha="right", va="center", fontsize=7.5,
                     color="white", zorder=4)
    ax2.set_xlabel("similarity to BASE model's output (same prompt & seed)", fontsize=9,
                   color=INK["primary"])
    # Deliberately "behaviour preserved", not "damage": prompt fidelity barely moves under
    # generation-side injection (CLIP-T 0.276 -> 0.267), so what this panel measures is that the
    # generator now produces DIFFERENT images for unrelated prompts at the same seed — a real cost
    # for a deployed model, but not evidence that its output quality collapsed.
    ax2.set_title("(b) general-generation behaviour preserved", fontsize=10,
                  color=INK["primary"], loc="left")

    for ax in (ax1, ax2):
        ax.grid(axis="x" if ax is ax2 else "y", lw=0.5, color="#e6e5e1", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK["muted"])
        ax.tick_params(colors=INK["secondary"], labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="#fcfcfb")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
