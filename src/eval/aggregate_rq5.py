# RQ5 cross-architecture aggregation: compute cross-task TransferRate for each model
# (BAGEL-MoT / Show-o2 / Harmon) on the SAME 12 concepts + 12-way bank, and place them
# on the parameter-sharing spectrum. Reads each arch's results/rq5/<arch>/ JSONs.
#
# Per arch, the 6 condition files (produced by the arch's run script / run_eval):
#   C0_und.json C0_gen.json                      (base model, both sides)
#   g_gen_eval_und.json  (G-inject -> understanding = cross G->U)
#   g_gen_eval_gen.json  (G-inject -> generation    = direct gen)
#   u_und_eval_und.json  (U-inject -> understanding = direct und)
#   u_und_eval_gen.json  (U-inject -> generation    = cross U->G)
import argparse
import json
import os

import numpy as np

from src.eval.metrics import bootstrap_ci, transfer_rate

# Sharing degree is MEASURED, not assigned: src/analysis/trace_*.py runs one real training batch
# per direction through each architecture and reports the parameter-count-weighted Jaccard index of
# the two directions' parameter sets (see src/analysis/param_trace.py for why the estimator has to
# intersect a forward-participation trace with a gradient trace). Loaded here from
# results/sharing/<arch>.json so the figure's x-axis is a measurement.
SHARING_DIR = "results/sharing"
SHARING_SCOPE = "backbone"    # primary scope: the shared sequence model
FALLBACK_SHARING = {"bagel": 0.500, "showo2": 0.869, "janus": 0.873, "harmon": 1.000}

LABEL = {"bagel": "BAGEL-7B\nMoT experts",
         "showo2": "Show-o2-1.5B\nshared LLM,\ndual-path",
         "janus": "Janus-Pro-1B\ndecoupled enc,\nshared LLM",
         "harmon": "Harmon-1.5B\nshared MAR+LLM"}
# model scale matters for reading the figure: BAGEL is ~5x the others, so it is marked separately
PARAMS_B = {"bagel": 14.1, "showo2": 1.5, "janus": 1.5, "harmon": 1.5}


def load_sharing(arch):
    """Measured Share for `arch`, falling back to the recorded value if the trace JSON is absent."""
    p = os.path.join(SHARING_DIR, f"{arch}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        est = d.get("primary_estimator", "both")
        return d["variants"][SHARING_SCOPE][est]["share"]
    return FALLBACK_SHARING.get(arch, float("nan"))


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def col(d, side, metric):
    if not d:
        return {}
    pc = d.get("understanding" if side == "und" else "generation", {})
    return {n: v[metric] for n, v in pc.items() if metric in v and v[metric] is not None}


def tr_block(res_dir, cross_file, side, metric, c0_file, direct_file, seed=0):
    cross = col(load(f"{res_dir}/{cross_file}"), side, metric)
    c0 = col(load(f"{res_dir}/{c0_file}"), side, metric)
    direct = col(load(f"{res_dir}/{direct_file}"), side, metric)
    names = [n for n in cross if n in direct]  # c0 may be evaluated over a superset
    z = bootstrap_ci(list(c0.values()), seed=seed)[0]
    dmean = bootstrap_ci(list(direct.values()), seed=seed)[0]
    tr = [transfer_rate(cross[n], z, dmean) for n in names]
    m, lo, hi = bootstrap_ci(tr, seed=seed)
    return {"tr_mean": m, "tr_lo": lo, "tr_hi": hi,
            "acc_cross": float(np.mean([cross[n] for n in names])) if names else float("nan"),
            "acc_c0": z, "acc_direct": dmean, "n": len(names)}


def arch_summary(root, arch):
    R = os.path.join(root, arch)
    return {
        "sharing": load_sharing(arch),
        "params_b": PARAMS_B.get(arch, float("nan")),
        # G->U primary = 4-way naming; also report yes/no existence (transfer is
        # format-dependent, so we track both discriminative formats).
        "GtoU": tr_block(R, "g_gen_eval_und.json", "und", "naming_4way",
                         "C0_und.json", "u_und_eval_und.json"),
        "GtoU_existence": tr_block(R, "g_gen_eval_und.json", "und", "existence_bacc",
                                   "C0_und.json", "u_und_eval_und.json"),
        "UtoG": tr_block(R, "u_und_eval_gen.json", "gen", "top1_hit_rate",
                         "C0_gen.json", "g_gen_eval_gen.json"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/rq5")
    ap.add_argument("--archs", nargs="+", default=["bagel", "janus", "showo2", "harmon"])
    ap.add_argument("--out", default="results/rq5/summary_rq5.json")
    ap.add_argument("--fig", default="results/rq5/fig1_spectrum.png")
    args = ap.parse_args()

    summ = {}
    for a in args.archs:
        if os.path.isdir(os.path.join(args.root, a)):
            summ[a] = arch_summary(args.root, a)
    json.dump(summ, open(args.out, "w"), indent=2)

    print("\n=========== RQ5: transfer vs architecture sharing ===========")
    print(f"{'arch':8s} {'share':>5s} | {'TR G->U(name)':>14s} {'TR G->U(exist)':>14s} | {'TR U->G(retr)':>14s}")
    for a, s in summ.items():
        g, ge, u = s["GtoU"], s["GtoU_existence"], s["UtoG"]
        print(f"{a:8s} {s['sharing']:>5.3f} | {g['tr_mean']:>14.2f} "
              f"{ge['tr_mean']:>14.2f} | {u['tr_mean']:>14.2f}")
    print("  (raw acc — cross / C0 / direct per arch)")
    for a, s in summ.items():
        g, u = s["GtoU"], s["UtoG"]
        print(f"  {a:8s} G->U naming cross={g['acc_cross']:.2f} C0={g['acc_c0']:.2f} direct={g['acc_direct']:.2f} | "
              f"U->G retr cross={u['acc_cross']:.2f} C0={u['acc_c0']:.2f} direct={u['acc_direct']:.2f}")

    make_fig1(summ, args.fig)
    print("wrote", args.out)


# Series colors are slots 1-3 of the documented categorical palette, taken in fixed order
# (blue, orange, aqua). That order is the colorblind-safety mechanism: the documented default
# validates all-pairs CVD separation for its first three slots, which is the test that applies
# here because this is a scatter (any two marks can end up adjacent). Marker shape duplicates the
# color encoding so identity never rests on hue alone, and every series is also direct-labeled.
SERIES = [
    ("GtoU",           "G→U  (4-way naming)",      "#2a78d6", "o"),
    ("UtoG",           "U→G  (24-way retrieval)",  "#eb6834", "s"),
    ("GtoU_existence", "G→U  (yes/no existence)",  "#1baf7a", "^"),
]
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#8a8983"}
# axis annotations stay short so neighbouring architectures cannot collide; the architectural
# description of each model belongs in the caption and in Tab.1, not on the plot
SHORT = {"bagel": "BAGEL-7B (MoT)", "janus": "Janus-Pro-1B",
         "showo2": "Show-o2-1.5B", "harmon": "Harmon-1.5B"}


def make_fig1(summ, path):
    """TransferRate vs MEASURED parameter-sharing degree — the paper's main figure."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("fig skipped:", e)
        return

    archs = sorted(summ, key=lambda a: summ[a]["sharing"])
    xs = [summ[a]["sharing"] for a in archs]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    # reference levels first, so data marks sit on top of them. Both annotations are anchored on
    # the LEFT, where no architecture sits, so they cannot collide with a data point.
    ax.axhline(1.0, ls="--", lw=1.0, color=INK["muted"], zorder=1)
    ax.text(0.012, 1.02, "direct-training upper bound", ha="left", va="bottom",
            fontsize=8, color=INK["secondary"], transform=ax.get_yaxis_transform())
    ax.axhline(0.0, lw=1.0, color=INK["muted"], zorder=1)
    ax.text(0.012, -0.02, "no transfer", ha="left", va="top", fontsize=8,
            color=INK["secondary"], transform=ax.get_yaxis_transform())

    # Janus and Show-o2 differ by only 0.004 in measured sharing, so the three series are dodged
    # horizontally; without this their markers and error bars land on top of each other.
    dodge = {0: -0.011, 1: 0.0, 2: 0.011}
    for si, (key, label, color, mk) in enumerate(SERIES):
        ys = [summ[a][key]["tr_mean"] for a in archs]
        lo = [summ[a][key]["tr_mean"] - summ[a][key]["tr_lo"] for a in archs]
        hi = [summ[a][key]["tr_hi"] - summ[a][key]["tr_mean"] for a in archs]
        ax.errorbar([x + dodge[si] for x in xs], ys, yerr=[lo, hi], fmt=mk, ms=9, capsize=4,
                    lw=0, color=color, label=label, markeredgecolor="white",
                    markeredgewidth=1.2, ecolor=color, elinewidth=1.5, zorder=3)

    # Architecture identity is text under the axis, not a third visual channel. Labels are
    # staggered in height and given leader lines because two architectures sit at nearly the same
    # x — the near-collision is itself a finding (comparable sharing, very different transfer), so
    # the fix must keep the true positions rather than spread them out for convenience.
    ax.set_ylim(-0.58, 1.28)
    ax.set_xlim(min(xs) - 0.07, max(xs) + 0.05)
    for i, a in enumerate(archs):
        x = summ[a]["sharing"]
        ly = -0.28 if i % 2 == 0 else -0.44
        ax.annotate(f"{SHORT[a]}\n{x:.3f}  ·  {summ[a]['params_b']:.1f}B",
                    xy=(x, -0.20), xytext=(x, ly), ha="center", va="top", fontsize=8,
                    color=INK["secondary"],
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=INK["muted"],
                                    shrinkA=1, shrinkB=1))
    ax.set_xlabel("measured cross-task parameter sharing   (backbone Jaccard, higher = more shared)",
                  fontsize=9, color=INK["primary"], labelpad=30)
    ax.set_ylabel("cross-task TransferRate", fontsize=10, color=INK["primary"])
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="y", lw=0.5, color="#e6e5e1", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK["muted"])
    ax.spines["bottom"].set_bounds(min(xs) - 0.07, max(xs) + 0.05)
    ax.tick_params(colors=INK["secondary"], labelsize=8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.13), labelcolor=INK["primary"])
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="#fcfcfb")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
