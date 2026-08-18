# Render the paper figures from results/main/summary.json:
#   Fig2  main transfer: accuracy panels (C0/direct/cross) + TransferRate bars w/ CI
#   Fig3  RQ4 LoRA-placement heatmap (inject-dir x placement -> cross-task metric)
#   Fig4  data-size curve (imgs/concept -> cross-task metric, per direction)
# Uses a non-interactive backend; writes PNGs under --fig_dir.
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _err(b):
    return [[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]]


def fig_main(S, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    # panel A: understanding naming_4way
    um = S.get("understanding_metrics", {}).get("naming_4way")
    gm = S.get("generation_metrics", {}).get("top1_hit_rate")
    if um:
        ax = axes[0]
        conds = ["C0", "direct", "cross_GtoU"]
        vals = [um[c]["mean"] for c in conds]
        errs = np.array([_err(um[c]) for c in conds]).squeeze(-1).T
        ax.bar(range(3), vals, yerr=errs, capsize=5,
               color=["#bbb", "#4c72b0", "#dd8452"])
        ax.axhline(0.25, ls="--", c="k", lw=0.8, label="chance")
        ax.set_xticks(range(3)); ax.set_xticklabels(["C0\n(base)", "direct\n(U-inj)", "cross\n(G→U)"])
        ax.set_title("Understanding: 4-way naming"); ax.set_ylim(0, 1.05); ax.legend()
    if gm:
        ax = axes[1]
        conds = ["C0", "direct", "cross_UtoG"]
        vals = [gm[c]["mean"] for c in conds]
        errs = np.array([_err(gm[c]) for c in conds]).squeeze(-1).T
        ax.bar(range(3), vals, yerr=errs, capsize=5,
               color=["#bbb", "#55a868", "#c44e52"])
        ax.axhline(1 / 24.0, ls="--", c="k", lw=0.8, label="chance (1/24)")
        ax.set_xticks(range(3)); ax.set_xticklabels(["C0\n(base)", "direct\n(G-inj)", "cross\n(U→G)"])
        ax.set_title("Generation: 24-way retrieval"); ax.set_ylim(0, 1.05); ax.legend()
    # panel C: TransferRate
    ax = axes[2]
    trg, tru = S.get("TR_GtoU"), S.get("TR_UtoG")
    labels, means, los, his = [], [], [], []
    if trg:
        labels.append("G→U"); means.append(trg["tr_mean"]); los.append(trg["tr_lo"]); his.append(trg["tr_hi"])
    if tru:
        labels.append("U→G"); means.append(tru["tr_mean"]); los.append(tru["tr_lo"]); his.append(tru["tr_hi"])
    if labels:
        errs = np.array([[m - lo for m, lo in zip(means, los)],
                         [hi - m for m, hi in zip(means, his)]])
        ax.bar(range(len(labels)), means, yerr=errs, capsize=6, color=["#dd8452", "#c44e52"])
        ax.axhline(0, c="k", lw=0.8); ax.axhline(1, ls="--", c="green", lw=0.8, label="direct upper bound")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
        ax.set_title("TransferRate (± 95% CI)"); ax.set_ylabel("TR"); ax.legend()
    fig.suptitle("Cross-task knowledge transfer in BAGEL-7B-MoT (24 injected concepts)")
    fig.tight_layout()
    fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def fig_placement(S, path):
    plc = S.get("placement_cross")
    if not plc:
        return
    placements = ["gen", "und", "both", "attn"]
    dirs = ["gen", "und"]
    M = np.full((2, 4), np.nan)
    for i, d in enumerate(dirs):
        for j, p in enumerate(placements):
            k = f"{d}_inject/{p}"
            if k in plc:
                M[i, j] = plc[k]["mean"]
    fig, ax = plt.subplots(figsize=(6, 3))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"LoRA:{p}" for p in placements])
    ax.set_yticks(range(2)); ax.set_yticklabels(["G-inject → U", "U-inject → G"])
    for i in range(2):
        for j in range(4):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        color="w" if M[i, j] < 0.6 else "k")
    fig.colorbar(im, label="cross-task primary metric")
    ax.set_title("RQ4: cross-task transfer vs LoRA placement")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def fig_datasize(S, path):
    ds = S.get("datasize_cross")
    if not ds:
        return
    ns = [10, 30, 60]
    fig, ax = plt.subplots(figsize=(6, 4))
    for d, color in [("gen", "#dd8452"), ("und", "#c44e52")]:
        ys, es = [], []
        for n in ns:
            k = f"{d}_inject/n{n}"
            b = ds.get(k)
            ys.append(b["mean"] if b else np.nan)
            es.append((b["hi"] - b["lo"]) / 2 if b else 0)
        lbl = "G→U" if d == "gen" else "U→G"
        ax.errorbar(ns, ys, yerr=es, marker="o", capsize=4, label=lbl, color=color)
    ax.set_xlabel("images per concept"); ax.set_ylabel("cross-task primary metric")
    ax.set_title("Data-size curve (cross-task transfer)"); ax.legend(); ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/main/summary.json")
    ap.add_argument("--fig_dir", default="results/main/figures")
    args = ap.parse_args()
    S = json.load(open(args.summary))
    os.makedirs(args.fig_dir, exist_ok=True)
    fig_main(S, os.path.join(args.fig_dir, "fig2_main_transfer.png"))
    fig_placement(S, os.path.join(args.fig_dir, "fig3_placement_heatmap.png"))
    fig_datasize(S, os.path.join(args.fig_dir, "fig4_datasize_curve.png"))


if __name__ == "__main__":
    main()
