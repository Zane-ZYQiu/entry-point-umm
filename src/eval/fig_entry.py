# Two curves, one x-axis: how far into the network an intervention can be applied and still work.
#
# Both curves optimise the SAME objective (align a new name's pooled state with the frozen model's
# own encoding of that concept's images) at the SAME site. They differ only in what is allowed to
# change:
#
#   activations -- one vector per concept added to the residual stream, all weights frozen, solved
#                  in closed form so the objective is satisfied EXACTLY (loss 0.0000) at every depth;
#   weights     -- a rank-32 adapter trained on the same objective for 480 steps.
#
# The relative size of the activation edit is held constant across depth by construction
# (|delta| / |name state| stays in 0.37-0.44 as the residual norm grows sixteen-fold), so the shape
# of the curve is not a perturbation-magnitude artefact.
#
#   python -m src.eval.fig_entry
import argparse
import glob
import json
import os
import re

import numpy as np

UND = ("understanding", "naming_4way")
GEN = ("generation", "top1_hit_rate")
DEPTH = {"embed": -1, "L0": 0, "L3": 3, "L7": 7, "L10": 10, "L14": 14, "L17": 17,
         "L21": 21, "L24": 24, "L25": 25, "L26": 26, "L27": 27, "final": 28}


def col(p, key, metric):
    if not os.path.exists(p):
        return []
    d = json.load(open(p))
    b = d.get(key, {})
    return [b[k][metric] for k in sorted(b) if b[k].get(metric) == b[k].get(metric)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", default="results/entry")
    ap.add_argument("--anchor", default="results/anchor")
    ap.add_argument("--out", default="results/entry/fig_entry.png")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.eval.metrics import bootstrap_ci

    def series_activation(side):
        key, metric = (UND if side == "und" else GEN)
        xs, ys, los, his = [], [], [], []
        for tag, x in sorted(DEPTH.items(), key=lambda kv: kv[1]):
            v = col(f"{args.entry}/ti_{tag}_eval_{side}.json", key, metric)
            if v:
                mu, lo, hi = bootstrap_ci(v)
                xs.append(x); ys.append(mu); los.append(lo); his.append(hi)
        return xs, ys, los, his

    def series_weights(side):
        """LoRA anchor runs, pooled over seeds at each depth."""
        key, metric = (UND if side == "und" else GEN)
        byd = {}
        for p in sorted(glob.glob(f"{args.anchor}/a_gen_anc_L*_eval_{side}.json")):
            m = re.match(r"a_gen_anc_L(\d+|final)_seed\d+_eval_", os.path.basename(p))
            if not m:
                continue
            x = 28 if m.group(1) == "final" else int(m.group(1))
            v = col(p, key, metric)
            if v:
                byd.setdefault(x, []).append(float(np.mean(v)))
        xs = sorted(byd)
        return xs, [float(np.mean(byd[x])) for x in xs], [min(byd[x]) for x in xs], \
            [max(byd[x]) for x in xs]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    floors = {"und": 0.254, "gen": 0.036}
    titles = {"und": "understanding: 4-way naming", "gen": "generation: identity (24-way)"}
    for ax, side in zip(axes, ("und", "gen")):
        for label, fn, c, mk in (("activations only (closed form, 0 steps)", series_activation,
                                  "#c44e52", "o"),
                                 ("weights (rank-32 adapter, 480 steps)", series_weights,
                                  "#4c72b0", "s")):
            xs, ys, lo, hi = fn(side)
            if not xs:
                continue
            ax.plot(xs, ys, marker=mk, color=c, lw=2, ms=6, label=label, zorder=3)
            ax.fill_between(xs, lo, hi, color=c, alpha=0.15, lw=0, zorder=2)
        ax.axhline(floors[side], color="#888", ls=":", lw=1.4, zorder=1)
        ax.text(0.4, floors[side] + 0.015, "untouched model", fontsize=8, color="#666")
        ax.axvline(27.5, color="#bbb", lw=1)
        ax.text(27.4, 1.02, "final norm", fontsize=8, color="#666", ha="right")
        ax.set_xlabel("site of the intervention (decoder layer of 28)")
        ax.set_title(titles[side], fontsize=11)
        ax.set_ylim(-0.03, 1.08)
        ax.grid(alpha=0.25, lw=0.6)
    axes[0].set_ylabel("accuracy on the held-out split")
    axes[0].legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    fig.suptitle("Same objective, satisfied at the same site — what may change is the whole effect",
                 fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=180)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
