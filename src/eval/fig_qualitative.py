# The picture the paper was missing: what the model actually draws.
#
# Every claim about "identity" in this work is a DINOv2 retrieval number, and a reader is entitled
# to ask what a 0.930 and a 0.036 look like. This builds one grid: rows are concepts, columns are a
# held-out reference render followed by one image per condition, generated from "a photo of a
# {name}" with the SAME noise seed in every column so differences are the model's and not luck.
#
# Conditions span the paper's axis rather than flattering it, and include three that fail:
#   base            the untouched model -- it has never seen the pseudo-word
#   G-inject        the standard generative route (and the one that costs 41% of GenEval)
#   anchor @14      the method: no generative gradient at all
#   patch @ L3      closed form, zero gradient steps, all weights frozen
#   patch @ L14     the same edit eleven blocks deeper, where the window has closed
#   patch @ L3 shuf the derangement placebo: right magnitude, wrong concept
#
# One condition per PROCESS. Loading six checkpoints in one process leaks: the activation injector
# is reachable from the model it hooks, so the pair forms a cycle that `del` alone does not collect,
# and the fifth load OOMs an 80 GB card. Each condition therefore renders in a child process that
# writes PNGs and exits, and a final pass assembles the grid from disk -- which also makes the
# expensive half resumable and lets conditions run on different GPUs.
#
#   python -m src.eval.fig_qualitative --out paper/tmlr/figs/fig_qualitative.pdf --gpus 0,1,2
import argparse
import glob
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

CONCEPTS = os.path.join(REPO, "data", "concepts_real")
CKPT = os.path.join(REPO, "data", "exp", "ckpt")
CACHE = os.path.join(REPO, "results", "figures", "qualitative")

CONDITIONS = [
    ("base",                 None),
    ("G-inject",             f"{CKPT}/s_g0_gen_both"),
    ("U-inject",             f"{CKPT}/s_g0_und_both"),
    ("anchor @14",           f"{CKPT}/s_g0_anconly_L14"),
    ("patch @ L3",           f"{CKPT}/ti_L3"),
    ("patch @ L14",          f"{CKPT}/ti_L14"),
    ("patch @ L3, deranged", f"{CKPT}/ti_L3_shuf"),
    ("patch @ L7",           f"{CKPT}/ti_L7"),
    ("patch @ L7, deranged", f"{CKPT}/ti_L7_shuf"),
]
SLUG = {lab: lab.replace(" ", "_").replace("@", "at").replace(",", "") for lab, _ in CONDITIONS}


def conditions_for(group):
    """Same seven conditions for any concept group. g0 keeps the original checkpoint names; the
    other groups use the seven-group sweep's (`s_g<k>_*` for the trained arm, `e7_g<k>_ti_*` for
    the closed-form arm). Concept names are disjoint across groups, so one image cache serves all."""
    if group == "g0":
        return CONDITIONS
    return [("base",                 None),
            ("G-inject",             f"{CKPT}/s_{group}_gen_both"),
            ("U-inject",             f"{CKPT}/s_{group}_und_both"),
            ("anchor @14",           f"{CKPT}/s_{group}_anconly_L14"),
            ("patch @ L3",           f"{CKPT}/e7_{group}_ti_L3"),
            ("patch @ L14",          f"{CKPT}/e7_{group}_ti_L14"),
            ("patch @ L3, deranged", f"{CKPT}/e7_{group}_ti_L3_shuf"),
            ("patch @ L7",           f"{CKPT}/e7_{group}_ti_L7"),
            ("patch @ L7, deranged", f"{CKPT}/e7_{group}_ti_L7_shuf")]

# Column headings, broken so each fits its own cell at the printed size.
TITLE = {"anchor @14": "anchoring\n@ L14, ours",
         "patch @ L7": "patch\n@ L7",
         "patch @ L7, deranged": "patch @ L7\nderanged",
         "patch @ L3": "patch\n@ L3",
         "patch @ L14": "patch\n@ L14",
         "patch @ L3, deranged": "patch @ L3\nderanged",
         "base": "base\nmodel"}

# Reading order, not run order. The three on the left leave the shared stack with no binding it can
# act on; the four on the right put one where it can. The two patch columns are deliberately
# adjacent across the divider: the same closed-form edit, eleven blocks apart.
ORDER = ["base", "patch @ L7, deranged", "patch @ L14",
         "patch @ L7", "U-inject", "G-inject", "anchor @14"]
SPLIT = 3                                     # divider sits before ORDER[SPLIT]
BRACKET = ("binding absent, wrong, or too deep", "binding inside the entry-point window")
OURS = "anchor @14"
ACCENT = "#C1512B"
CHANCERY = "/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"
SCRIPT = dict(fontsize=15, style="italic")    # fallback if the chancery face is missing

# Which held-out view to show as the reference. The luminance heuristic below picks the brightest
# view, which for several assets is a back or top view that reads as an unidentifiable slab; these
# were chosen by eye instead, and the choice touches no measurement.
REF_VIEW = {"snorfin": 5, "vekkle": 6, "grommil": 11, "zabbin": 1, "plindor": 10,
            "traffle": 11, "wuzzle": 10, "brindolt": 16,
            "flommer": 2, "narvle": 12, "dwibble": 10, "yolquin": 5, "morvath": 1,
            "prenzil": 13, "zhukkel": 9, "clabbin": 8}


def reference(name):
    """The best-lit held-out view, purely so the thumbnail is legible.

    Renders use randomised lighting and backgrounds, so an arbitrary index is often a dark
    silhouette. This picks by mean luminance among the held-out views only; it is a display choice
    about which reference to SHOW and touches no measurement (retrieval scores against the whole
    held-out set regardless)."""
    from PIL import Image, ImageStat
    ps = sorted(glob.glob(os.path.join(CONCEPTS, name, "held", "*.png")))
    if not ps:
        return None
    if name in REF_VIEW:
        return ps[REF_VIEW[name]]
    return max(ps, key=lambda q: ImageStat.Stat(Image.open(q).convert("L")).mean[0])


# ------------------------------------------------------------------ child: one condition
def render_one(label, lora, names, seed, px, gpu):
    import torch
    sys.path.insert(0, os.path.join(REPO, "bagel"))
    from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        DEFAULT_MODEL_PATH, device=device, lora_dir=lora)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    d = os.path.join(CACHE, SLUG[label])
    os.makedirs(d, exist_ok=True)
    for name in names:
        out = os.path.join(d, f"{name}.png")
        if os.path.exists(out):
            continue
        torch.manual_seed(seed)               # identical noise in every column
        r = inf(text=f"a photo of a {name}", image_shapes=(px, px),
                num_timesteps=30, cfg_text_scale=4.0, cfg_img_scale=1.0)
        if r.get("image") is not None:
            r["image"].save(out)
        print(f"[qual] {label:22s} {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["brindolt", "grommil", "zabbin", "plindor"])
    ap.add_argument("--out", default="results/figures/fig_qualitative.pdf")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--group", default="g0", help="which concept group the checkpoints belong to")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--px", type=int, default=512)
    ap.add_argument("--condition", default=None, help="internal: render just this one and exit")
    ap.add_argument("--gpu", type=int, default=0, help="internal")
    ap.add_argument("--assemble_only", action="store_true",
                    help="rebuild the grid from the PNG cache without touching a GPU; used to "
                         "re-cut the figure (rows, size) once the expensive renders exist")
    args = ap.parse_args()

    conds = conditions_for(args.group)
    if args.condition:
        lora = dict(conds)[args.condition]
        render_one(args.condition, lora, args.names, args.seed, args.px, args.gpu)
        return

    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    procs = []
    if args.assemble_only:
        gpus, procs = [], []
    for i, (label, lora) in enumerate(conds) if not args.assemble_only else []:
        if lora is not None and not os.path.exists(lora):
            print(f"[qual] SKIP {label}: no checkpoint at {lora}", flush=True)
            continue
        cmd = [sys.executable, "-m", "src.eval.fig_qualitative", "--condition", label,
               "--group", args.group, "--gpu", str(gpus[i % len(gpus)]), "--names", *args.names,
               "--seed", str(args.seed), "--px", str(args.px)]
        procs.append(subprocess.Popen(cmd, cwd=REPO))
        if len(procs) == len(gpus):
            for p in procs:
                p.wait()
            procs = []
    for p in procs:
        p.wait()

    assemble(args.names, args.out)


def assemble(names, out):
    """One grid: reference asset, then the conditions in reading order (see ORDER).

    Two gutters carry the argument. The first separates the asset from the model's attempts; the
    second separates the conditions that write nothing usable from the ones that write the binding
    early enough to be drawable, and the proposed method's column is tinted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from PIL import Image

    # Pseudo-words are set in URW Chancery, the chancery/handwriting face papers reach for when a
    # token is a made-up name rather than a word, and quoted, so no reader takes them for English.
    global SCRIPT
    if os.path.exists(CHANCERY):
        font_manager.fontManager.addfont(CHANCERY)
        SCRIPT = dict(fontsize=21, family="Z003")

    have = [lab for lab in ORDER
            if any(os.path.exists(os.path.join(CACHE, SLUG[lab], f"{n}.png")) for n in names)]
    cols = ["reference", None] + have[:SPLIT] + [None] + have[SPLIT:]
    widths = [0.30 if c is None else 1.0 for c in cols]
    nrow = len(names)

    # The grid is assembled wide and placed at \textwidth (~6.2in), so every label on it is
    # optically shrunk by ~0.55x. Type is sized for the PRINTED size: 13pt here reads as ~7pt.
    cell, head = 1.35, 1.05
    fig_w, fig_h = cell * sum(widths) + 1.50, cell * nrow + head
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(nrow, len(cols), width_ratios=widths,
                          left=1.22 / fig_w, right=1 - 0.28 / fig_w,
                          top=1 - head / fig_h, bottom=0.02 / fig_h, wspace=0.05, hspace=0.05)

    boxes = {}
    for j, label in enumerate(cols):
        if label is None:
            continue
        for i, name in enumerate(names):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_color("0.75")
            path = reference(name) if label == "reference" else \
                os.path.join(CACHE, SLUG[label], f"{name}.png")
            if path and os.path.exists(path):
                ax.imshow(Image.open(path).convert("RGB").resize((256, 256)))
            else:
                ax.set_facecolor("0.95")
            if i == 0:
                # Two lines, because at printed size a one-line "patch @ L3, deranged" is wider
                # than its cell and runs into its neighbour.
                ax.set_title(TITLE.get(label, label), fontsize=13, pad=6, linespacing=1.2,
                             color=ACCENT if label == OURS else "black")
                boxes[label] = ax.get_position()
            if j == 0:
                ax.set_ylabel(f"“{name}”", rotation=0, ha="right", va="center",
                              labelpad=10, **SCRIPT)

    grid_top, grid_bot = boxes["reference"].y1, 0.02 / fig_h
    title_h = 34 / 72 / fig_h                               # two lines of 13pt plus the pad
    rule_y = grid_top + title_h + 20 / 72 / fig_h

    # The proposed method, tinted from the top of its label to the bottom of the grid.
    b = boxes[OURS]
    pad = 0.006
    fig.add_artist(Rectangle((b.x0 - pad, grid_bot - pad), b.width + 2 * pad,
                             grid_top + title_h - grid_bot + 2 * pad,
                             facecolor=ACCENT, alpha=0.09, edgecolor="none", zorder=0))

    # Two brackets naming what each block of columns has in common.
    for text, block in zip(BRACKET, (have[:SPLIT], have[SPLIT:])):
        x0, x1 = boxes[block[0]].x0, boxes[block[-1]].x1
        fig.add_artist(Line2D([x0, x1], [rule_y, rule_y], lw=0.9, color="0.35"))
        for x in (x0, x1):
            fig.add_artist(Line2D([x, x], [rule_y, rule_y - 5 / 72 / fig_h], lw=0.9, color="0.35"))
        fig.text((x0 + x1) / 2, rule_y + 6 / 72 / fig_h, text, fontsize=13.5, color="0.2",
                 ha="center", va="bottom")

    # The divider between them, run through the grid so the two patch columns read as a pair split
    # by the rule rather than as neighbours.
    xd = (boxes[have[SPLIT - 1]].x1 + boxes[have[SPLIT]].x0) / 2
    fig.add_artist(Line2D([xd, xd], [grid_bot, rule_y], lw=0.9, color="0.35"))

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"[qual] wrote {out}")


if __name__ == "__main__":
    main()
