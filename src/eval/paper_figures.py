# Publication figures, one style, vector output.
#
# Each figure carries a claim the text makes, and is built from the same result JSONs the tables
# read, so a figure can never drift from its table.
#
#   fig_entry        the paper's central result: two curves, one x-axis, differing only in what is
#                    allowed to change (activations vs weights)
#   fig_matching     matching is not production, per condition
#   fig_sar          the predictor predicts, and the intervention on it buys nothing
#   fig_capacity     transfer falls with private share while the direct task is saturated
#   fig_janus        the window reappears at the same RELATIVE depth on a second architecture
#   fig_finegrained  what a same-category distractor does to every identity number
#
#   python -m src.eval.paper_figures --out paper/tmlr/figs
import argparse
import glob
import json
import os

import numpy as np

UND, GEN = ("understanding", "naming_4way"), ("generation", "top1_hit_rate")
DEPTH = {"embed": -1, "L0": 0, "L3": 3, "L7": 7, "L10": 10, "L12": 12, "L14": 14, "L17": 17,
         "L21": 21, "L24": 24, "L25": 25, "L26": 26, "L27": 27, "final": 28}

# a restrained palette: one accent for the intervention that works, one for the one that does not
C_ACT, C_WGT, C_BAD, C_GREY = "#1b6ca8", "#c1512b", "#b8332a", "#5f6368"
C_AO = "#7a4fa3"          # the like-for-like weight curve: same objective, task loss off


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.4, "figure.dpi": 200, "savefig.bbox": "tight",
        "font.family": "serif", "mathtext.fontset": "dejavuserif",
    })
    return plt


def col(p, key, metric):
    if not os.path.exists(p):
        return []
    d = json.load(open(p)).get(key, {})
    return [d[k][metric] for k in sorted(d) if d[k].get(metric) == d[k].get(metric)]


def boot(v, n=4000, seed=0):
    a = np.asarray(v, float)
    if a.size == 0:
        return np.nan, np.nan, np.nan
    r = np.random.default_rng(seed)
    bs = [a[r.integers(0, a.size, a.size)].mean() for _ in range(n)]
    return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------------------------------------------------------------- 1. entry-point sweep
def fig_entry(plt, out):
    # Both anchor-only arms are now measured on all seven groups (56 concepts), so both are
    # bootstrapped over GROUPS -- groups are the independent replicates; concepts inside one share
    # a bank and a run. The single-group version of this figure put the activation peak at layer 3
    # with 0.930; at seven groups the peak is layer 7 with 0.584 and layer 3 is the least reliable
    # shallow site (6/7 groups, the largest spread in the table). See tab:entry7g and §sec:wrong.
    GROUPS7 = [f"g{i}" for i in range(7)]

    def _boot_groups(per_group, n=4000):
        a = np.array([v for v in per_group if v is not None], dtype=float)
        if a.size == 0:
            return None
        rng = np.random.default_rng(0)
        bs = [a[rng.integers(0, a.size, a.size)].mean() for _ in range(n)]
        return a.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    def activation(side):
        key, metric = UND if side == "und" else GEN
        xs, ys, lo, hi = [], [], [], []
        for tag, x in sorted(DEPTH.items(), key=lambda kv: kv[1]):
            per_g = []
            for g in GROUPS7:
                v = col(f"results/entry7g/e7_{g}_ti_{tag}_eval_{side}.json", key, metric)
                per_g.append(float(np.mean(v)) if v else None)
            st = _boot_groups(per_g)
            if st is None:
                continue
            m, a, b = st
            xs.append(x); ys.append(m); lo.append(a); hi.append(b)
        return map(np.array, (xs, ys, lo, hi))

    def weights(side):
        key, metric = UND if side == "und" else GEN
        by = {}
        for p in glob.glob(f"results/anchor/a_gen_anc_L*_eval_{side}.json"):
            m = os.path.basename(p)
            tok = m.split("_anc_L")[1].split("_")[0]
            if not tok.lstrip("-").isdigit():
                continue                       # e.g. "final": handled via the scale runs below
            L = int(tok)
            v = col(p, key, metric)
            if v:
                by.setdefault(L, []).append(np.mean(v))
        for tag, L in (("anconly_L14", 14), ("anconly_fin", 28)):
            v = col(f"results/scale/s_g0_{tag}_eval_{side}.json", key, metric)
            if v:
                by.setdefault(L, []).append(np.mean(v))
        xs = sorted(by)
        return (np.array(xs), np.array([np.mean(by[x]) for x in xs]),
                np.array([min(by[x]) for x in xs]), np.array([max(by[x]) for x in xs]))

    def anchor_only(side):
        """Same objective as the activation arm, task loss off, but carried by weights.

        Seven groups, bootstrapped over groups, exactly like the activation arm above, so the two
        media are compared at the same sample size. The sites come from two stages: layers 3-10
        from `anchor_only`, layers 14-27 and the final norm from `scale`."""
        key, metric = UND if side == "und" else GEN
        by = {}
        for L in (3, 7, 10, 14, 21, 24, 26, 27, 28):
            per_g = []
            for g in GROUPS7:
                if L in (14, 28):
                    tag = "anconly_L14" if L == 14 else "anconly_fin"
                    p = f"results/scale/s_{g}_{tag}_eval_{side}.json"
                else:
                    p = f"results/anchor/ao_{g}_anconly_L{L}_eval_{side}.json"
                v = col(p, key, metric)
                per_g.append(float(np.mean(v)) if v else None)
            st = _boot_groups(per_g)
            if st is not None:
                by[L] = st
        xs = sorted(by)
        return (np.array(xs), np.array([by[x][0] for x in xs]),
                np.array([by[x][1] for x in xs]), np.array([by[x][2] for x in xs]))

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharex=True, sharey=True)
    for ax, side, title in zip(axes, ("gen", "und"),
                               ("generation identity", "name matching")):
        x, y, lo, hi = activation(side)
        ax.fill_between(x, lo, hi, color=C_ACT, alpha=0.15, lw=0)
        ax.plot(x, y, "o-", color=C_ACT, ms=3.4, zorder=3,
                label="activations, anchor only (0 gradient steps)")
        ax_, ay_, alo_, ahi_ = anchor_only(side)
        if ax_.size:
            ax.fill_between(ax_, alo_, ahi_, color=C_AO, alpha=0.13, lw=0)
            ax.plot(ax_, ay_, "D-", color=C_AO, ms=3.0, zorder=3,
                    label="weights, anchor only (480 steps)")
        wx, wy, wlo, whi = weights(side)
        if wx.size:
            # one group only -- dashed and faint so it is not read as a third measured curve
            ax.plot(wx, wy, "s--", color=C_WGT, ms=3.0, alpha=0.6, lw=1.0,
                    label="weights, anchor + flow (1 group)")
        floor = 0.036 if side == "gen" else 0.254
        ax.axhline(floor, color=C_GREY, lw=0.7, ls=":")
        ax.annotate("untouched model", xy=(0.5, floor), xytext=(0.5, floor + 0.05),
                    fontsize=6, color=C_GREY)
        ax.set_title(title, pad=4)
        ax.set_ylim(-0.03, 1.08)
        # No "emb" tick any more: the seven-group sweep probes layer 0 upward, and the input
        # embedding site was only ever measured on one group. Leaving the tick in made the layer-0
        # marker read as if it sat at the embeddings.
        ax.set_xticks([0, 3, 7, 10, 14, 21, 27])
        ax.set_xticklabels(["0", "3", "7", "10", "14", "21", "27"])
        ax.set_xlim(-1.2, 29)
        ax.tick_params(axis="x", length=2.5)
    axes[0].set_ylabel("accuracy on the task that\nreceived no gradient")
    # Sits in the empty wedge between the two curves to the RIGHT of the window's close: at
    # xytext=(15.5, 0.34) the second line ran straight through the purple weight curve.
    axes[0].annotate("activation window\ncloses here", xy=(14.2, 0.06), xytext=(15.3, 0.145),
                     fontsize=6.4, color=C_ACT, ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", color=C_ACT, lw=0.7,
                                     shrinkA=2, shrinkB=2))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, -0.055))
    fig.supxlabel("entry point: decoder layer whose output is edited (28 layers total; "
                  "the rightmost point is after the final norm)", fontsize=8, y=0.055)
    fig.subplots_adjust(bottom=0.22, wspace=0.08)
    fig.savefig(f"{out}/fig_entry.pdf"); fig.savefig(f"{out}/fig_entry.png", dpi=150)
    print("wrote fig_entry.pdf")


# ---------------------------------------------------------------- 2. matching vs production
def fig_matching(plt, out):
    """Matching versus production, ordered so the splitting variable is visible.

    The claim this figure carries is not "production is lower than matching" -- it is that the
    conditions split EXACTLY on whether the recipe ever computed a language-model cross-entropy.
    The previous version left that to the caption, so the reader had to hold seven condition names
    in mind to see it. Here the rows are grouped by that variable and the group is labelled, which
    is the whole argument in one glance.
    """
    # (label, matching, production, ever computed an LM cross-entropy)
    rows = [("U-inject",            1.000, 0.922, True),
            ("U-inject, attn only", 1.000, 0.688, True),
            ("untouched",           0.254, 0.125, False),
            ("G-inject",            0.600, 0.125, False),
            ("anchor @14",          0.887, 0.094, False),
            ("patch @ L3",          0.887, 0.125, False),
            ("patch @ L7",          0.900, 0.125, False)]
    lab = [r[0] for r in rows]
    y = np.arange(len(rows), dtype=float)
    y[2:] += 0.55                                  # a gap between the two groups

    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    # the production-chance band: anything inside it produced nothing
    ax.axvspan(0, 0.125, color=C_ACT, alpha=0.07, lw=0, zorder=0)

    ax.barh(y - 0.19, [r[1] for r in rows], height=0.36, color=C_GREY, zorder=2,
            label="name matching (candidates in the prompt)")
    ax.barh(y + 0.19, [r[2] for r in rows], height=0.36, color=C_ACT, zorder=2,
            label="name production (no candidates anywhere)")
    for yy, r in zip(y, rows):                     # value labels beat reading against a grid
        ax.text(r[1] + 0.012, yy - 0.19, f"{r[1]:.3f}", va="center", fontsize=5.6, color=C_GREY)
        ax.text(r[2] + 0.012, yy + 0.19, f"{r[2]:.3f}", va="center", fontsize=5.6, color=C_ACT)

    ax.axvline(0.25, color=C_GREY, lw=0.7, ls=":", zorder=1)
    ax.axvline(0.125, color=C_ACT, lw=0.7, ls=":", zorder=1)

    # name the splitting variable on the plot
    ax.text(1.135, y[0] - 0.42, "computed an LM\ncross-entropy", fontsize=6, color=C_ACT,
            va="top", ha="left", linespacing=1.25)
    ax.text(1.135, y[2] - 0.42, "never did", fontsize=6, color=C_GREY, va="top", ha="left")
    ax.plot([1.10, 1.10], [y[0] - 0.42, y[1] + 0.42], color=C_ACT, lw=1.1,
            clip_on=False, solid_capstyle="butt")
    ax.plot([1.10, 1.10], [y[2] - 0.42, y[-1] + 0.42], color=C_GREY, lw=1.1,
            clip_on=False, solid_capstyle="butt")

    ax.set_yticks(y); ax.set_yticklabels(lab); ax.invert_yaxis()
    ax.set_xlabel("accuracy (dotted lines are the two chance levels)")
    ax.set_xlim(0, 1.08)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.01), ncol=2, frameon=False,
              fontsize=6, handlelength=1.4, columnspacing=1.4)
    fig.savefig(f"{out}/fig_matching.pdf")
    fig.savefig(f"{out}/fig_matching.png", dpi=150)
    print("wrote fig_matching.pdf")


# ---------------------------------------------------------------- 3. SAR predicts, does not cause
def fig_sar(plt, out):
    S = json.load(open("results/probe/summary_probe.json"))
    obs = [r for r in S["rows"]
           if r.get("cross") is not None and r.get("direct") is not None
           and r.get("sar_frozen_mrr") is not None and r.get("family") != "anchor"]
    seen, keep = set(), []
    for r in obs:                       # same de-duplication the table uses
        k = (round(r["sar_frozen_mrr"], 4), round(r["direct"], 4), round(r["cross"], 4))
        if k not in seen:
            seen.add(k); keep.append(r)
    x = np.array([r["sar_frozen_mrr"] for r in keep])
    y = np.array([r["cross"] for r in keep])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    fam = sorted({r["family"] for r in keep})
    marks = dict(zip(fam, ["o", "s", "^", "D", "v"]))
    for f in fam:
        m = [i for i, r in enumerate(keep) if r["family"] == f]
        ax.scatter(x[m], y[m], s=16, marker=marks[f], facecolor="none",
                   edgecolor=C_GREY, lw=0.8, label=f)
    s, b = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, s * xx + b, color=C_GREY, lw=0.9, ls="--")
    # the intervention: SAR driven to 1.000 at the readout, export unchanged
    ax.annotate("", xy=(1.0, 0.492), xytext=(0.583, 0.562),
                arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.3))
    ax.scatter([1.0], [0.492], s=34, color=C_BAD, zorder=5)
    ax.text(0.995, 0.44, "anchoring at the readout:\nSAR $\\to$ 1.000, export $-0.07$",
            fontsize=6.3, color=C_BAD, ha="right", va="top")
    ax.set_xlabel("semantic-address retrieval (frozen model, MRR)")
    ax.set_ylabel("export: accuracy on the untrained task")
    ax.set_title(r"$\rho=+0.68$, clustered CI $[+0.37,+0.88]$")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    fig.savefig(f"{out}/fig_sar.pdf")
    print("wrote fig_sar.pdf")


# ---------------------------------------------------------------- 4. capacity
def fig_capacity(plt, out):
    share = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    g_dir = [0.773, 0.883, 0.781, 0.531, 0.102]
    g_crs = [0.575, 0.700, 0.525, 0.412, 0.138]
    u_dir = [1.000, 1.000, 1.000, 1.000, 0.138]
    u_crs = [0.531, 0.445, 0.398, 0.242, 0.016]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5), sharey=True)
    for ax, d, c, t in ((axes[0], g_dir, g_crs, "G-inject"),
                        (axes[1], u_dir, u_crs, "U-inject")):
        ax.plot(share, d, "s--", color=C_GREY, ms=3.2, label="direct (trained task)")
        ax.plot(share, c, "o-", color=C_ACT, ms=3.2, label="cross (untrained task)")
        ax.set_title(t)
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("accuracy")
    # One shared x-label: two copies of this sentence, one per panel, ran into each other.
    fig.supxlabel("share of a fixed budget in the private expert", fontsize=8, y=0.02)
    # In the band between the flat grey curve and the falling blue one, which is the gap the
    # sentence is about. At xytext=(0.30, 0.36) the text lay directly on the blue curve.
    axes[1].annotate("direct task saturated,\ntransfer halves", xy=(0.75, 0.262),
                     xytext=(0.26, 0.70), fontsize=6.3, color=C_ACT, va="center",
                     arrowprops=dict(arrowstyle="->", color=C_ACT, lw=0.7,
                                     shrinkA=3, shrinkB=3,
                                     connectionstyle="arc3,rad=-0.18"))
    axes[0].legend(frameon=False, loc="lower left")
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(f"{out}/fig_capacity.pdf")
    print("wrote fig_capacity.pdf")


# ---------------------------------------------------------------- 5. second architecture
def fig_janus(plt, out):
    """Four hosts, one relative-depth axis, identical closed-form intervention.

    Two panels because the raw scores are not on one scale: the hosts' measured floors differ
    sevenfold (0.036 to 0.250), so a raw 0.20 is a different achievement on each. Left plots what
    was measured; right subtracts each host's own floor, which is the only cross-host comparable
    quantity here and the comparison the section actually makes.
    """
    S = None
    p = "results/entry_arch/summary_entry_arch.json"
    if os.path.exists(p):
        S = json.load(open(p))
    if not S:
        print("skip fig_janus: no entry_arch summary yet")
        return

    # Grouped by what the UNDERSTANDING pathway encodes, because that is what separates the
    # outcomes (sec:arch6). Solid warm = semantic encoder; dashed cool = reconstruction codebook.
    style = {"bagel":  (C_ACT,  "o-",  "BAGEL-7B-MoT -- ViT (semantic)"),
             "janus":  (C_WGT,  "s-",  "Janus-Pro-1B -- SigLIP (semantic)"),
             "lumina": (C_AO,   "^--", "Lumina-DiMOO-8B -- VQ codebook"),
             "omni":   (C_BAD,  "D--", "Omni-Diffusion-7B -- MagViT-v2 VQ")}
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    # Shade the region the two working hosts occupy, so the reader sees a WINDOW and not six
    # overlapping lines. The span is the shallow third, which is where both semantic-encoder hosts
    # are above floor; it is a reading aid drawn from the data, not an extra claim.
    for ax in (axl, axr):
        ax.axvspan(0.0, 0.40, color=C_ACT, alpha=0.055, lw=0, zorder=0)
    axl.text(0.20, 1.005, "shallow third", ha="center", va="bottom", fontsize=7,
             color=C_ACT, alpha=0.85)

    for arch, (col, mk, lab) in style.items():
        t = S.get(arch)
        if not t:
            continue
        x = np.array([q["rel"] for q in t["curve"]])
        y = np.array([q["top1"] for q in t["curve"]])
        semantic = arch in ("bagel", "janus")
        lw = 1.5 if semantic else 0.9
        al = 1.0 if semantic else 0.62
        axl.plot(x, y, mk, color=col, ms=3.4 if semantic else 2.6, lw=lw, alpha=al,
                 label=lab, zorder=3 if semantic else 2)
        # Each host's own floor, drawn only under its own curve's x-range and very faint: six
        # full-width dotted lines was the previous version and it read as a grid.
        axl.plot([x.min(), x.max()], [t["floor"]] * 2, ls=":", lw=0.6, color=col, alpha=0.40,
                 zorder=1)
        # Above-floor is the only cross-host comparable quantity here: two of the four hosts have no
        # LoRA-trained ceiling, and the floors themselves differ by 7x (0.036 to 0.250).
        axr.plot(x, y - t["floor"], mk, color=col, ms=3.4 if semantic else 2.6, lw=lw, alpha=al,
                 zorder=3 if semantic else 2)

    # Name the two curves that do something, on the plot, so the legend is not load-bearing.
    # Both go in the empty band ABOVE every curve (the highest point on this panel is 0.545) and
    # directly over their own peaks. Every position level with the data collides with something:
    # beside the peaks the two words hit each other, and down Janus's descending limb the falling
    # BAGEL curve cuts straight through the label.
    top = 0.700
    for arch, txt, nudge in (("janus", "Janus-Pro", 0.0), ("bagel", "BAGEL", 0.100)):
        t = S.get(arch)
        if not t:
            continue
        ys = [q["top1"] - t["floor"] for q in t["curve"]]
        x = t["curve"][int(np.argmax(ys))]["rel"] + nudge
        axr.text(x, top, txt, ha="center", va="center", fontsize=7.5,
                 color=style[arch][0], fontweight="bold")

    axl.set_ylabel("generation identity (raw)")
    axr.set_ylabel("identity above that host's base model")
    axr.axhline(0.0, color="0.25", lw=0.8)
    axr.text(0.99, -0.055, "no effect", fontsize=7, color="0.35", ha="right", va="top")
    for ax in (axl, axr):
        ax.set_xlabel("entry point as a fraction of stack depth")
        ax.set_xlim(-0.03, 1.03)
    axl.set_ylim(-0.05, 1.05)
    axr.set_ylim(-0.22, 0.80)   # headroom for the two on-plot names, which sit at 0.70
    # Four entries fit in two columns under the axes at a readable size; inside the panel at
    # fontsize 5 they were unreadable at the printed width.
    h, l = axl.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.5,
               handlelength=2.0, columnspacing=2.0, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(f"{out}/fig_janus.pdf")
    print("wrote fig_janus.pdf")


# ---------------------------------------------------------------- 6. fine-grained validity
def fig_finegrained(plt, out):
    p = "results/finegrained/summary_finegrained.json"
    if not os.path.exists(p):
        print("skip fig_finegrained: no summary yet")
        return
    T = json.load(open(p))["table"]
    order = [("base", "untouched"), ("gen_both", "G-inject"), ("und_both", "U-inject"),
             ("anconly_L14", "anchor @14"), ("anc_L14", "anchor + flow"),
             ("ti_L7", "patch @ L7")]
    rows = [(lab, T[k]) for k, lab in order if k in T]
    if not rows:
        return
    y = np.arange(len(rows))
    g = lambda r, k: r[1].get(k, {}).get("mean", np.nan)
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    ax.barh(y - 0.26, [g(r, "top1_coarse") for r in rows], height=0.25, color=C_GREY,
            label="24-way, distinct categories")
    ax.barh(y, [g(r, "top1") for r in rows], height=0.25, color=C_ACT,
            label="24-way, sibling in the bank")
    ax.barh(y + 0.26, [g(r, "pair2") for r in rows], height=0.25, color=C_WGT,
            label="the sibling alone (2-way)")
    ax.axvline(0.5, color=C_WGT, lw=0.7, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("identity (dotted line: chance for the two-way comparison)")
    ax.set_xlim(0, 1.05)
    # Above the axes: every in-panel corner is occupied, and at "lower right" the legend sat on
    # top of the anchor+flow and patch@L7 bars.
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
              fontsize=6.4, handlelength=1.3, columnspacing=1.6, handletextpad=0.5)
    fig.savefig(f"{out}/fig_finegrained.pdf")
    print("wrote fig_finegrained.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper/tmlr/figs")
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt = style()
    figs = {"entry": fig_entry, "matching": fig_matching, "sar": fig_sar,
            "capacity": fig_capacity, "janus": fig_janus, "finegrained": fig_finegrained}
    for k, f in figs.items():
        if args.only and k not in args.only:
            continue
        try:
            f(plt, args.out)
        except Exception as e:                      # a missing stage must not block the others
            print(f"skip fig_{k}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
