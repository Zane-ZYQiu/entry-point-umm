# Entry-point sweep on Janus-Pro-1B, against BAGEL's.
#
# The point of the table is the RELATIVE depth column. BAGEL is 28 blocks and peaks at 3; Janus is
# 24 blocks. If the window is a property of deep stacks rather than of BAGEL, the peak should land
# near 0.11 of the way up in both, and the collapse near half depth in both. If Janus peaked at,
# say, 0.6 of depth, the BAGEL result would be architecture-specific and the paper would have to
# say so.
#
# Floors and ceilings for Janus come from the four-architecture study on the same 12 concepts and
# the same 12-way bank: untouched model 0.052, LoRA trained directly on generation 0.625.
import argparse
import glob
import json
import os
import re

BAGEL = {  # identity from the BAGEL entry sweep, 8 concepts, 24-way bank (results/entry)
    -2: 0.023, 0: 0.273, 3: 0.930, 7: 0.828, 10: 0.469, 14: 0.023, 17: 0.023, 21: 0.023,
    24: 0.023, -1: 0.023}
BAGEL_LAYERS = 28
JANUS_BASE, JANUS_LORA = 0.052, 0.625


def rel(layer, n):
    if layer == -2:
        return 0.0
    if layer == -1:
        return 1.0
    return (layer + 1) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/janus_entry")
    ap.add_argument("--out", default="results/janus_entry/summary_janus_entry.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(f"{args.res}/janus_L*.json")):
        d = json.load(open(p))
        tag = os.path.basename(p)[len("janus_"):-len(".json")]
        rows.append({"tag": tag, "layer": d["layer"], "shuffled": d.get("shuffle", False),
                     "n_layers": d["n_layers"], "top1": d["mean_top1"],
                     "rel_depth": rel(d["layer"], d["n_layers"]),
                     "centred_cos": d.get("centred_cos"),
                     "delta_rel_norm": d.get("delta_rel_norm")})
    rows.sort(key=lambda r: (r["shuffled"], r["rel_depth"]))
    json.dump({"rows": rows, "janus_base": JANUS_BASE, "janus_lora": JANUS_LORA},
              open(args.out, "w"), indent=2)

    real = [r for r in rows if not r["shuffled"]]
    best = max(real, key=lambda r: r["top1"]) if real else None
    print(f"{'site':16s}{'rel depth':>11s}{'identity':>11s}{'centred cos':>13s}{'|d|/|s|':>10s}")
    for r in rows:
        nm = r["tag"] + (" (placebo)" if r["shuffled"] else "")
        print(f"{nm:16s}{r['rel_depth']:>11.2f}{r['top1']:>11.3f}"
              f"{(r['centred_cos'] or 0):>13.4f}{(r['delta_rel_norm'] or 0):>10.3f}")
    if best:
        print(f"\nJanus peak: layer {best['layer']} of {best['n_layers']} "
              f"(relative depth {best['rel_depth']:.2f}), identity {best['top1']:.3f}")
        print(f"  floor {JANUS_BASE:.3f}, LoRA-trained ceiling {JANUS_LORA:.3f}")
        print(f"BAGEL peak: layer 3 of {BAGEL_LAYERS} (relative depth "
              f"{rel(3, BAGEL_LAYERS):.2f}), identity {BAGEL[3]:.3f}")

    if args.md:
        print("\n--- markdown ---\n")
        print("| site | relative depth | Janus-Pro-1B identity | BAGEL identity at the nearest "
              "relative depth |")
        print("|---|---|---|---|")
        for r in real:
            # nearest BAGEL site by relative depth, for a like-for-like read across two stacks
            nb = min(BAGEL, key=lambda L: abs(rel(L, BAGEL_LAYERS) - r["rel_depth"]))
            lab = {-2: "input embeddings", -1: "last block"}.get(r["layer"],
                                                                 f"layer {r['layer']}")
            nlab = {-2: "embeddings", -1: "last block"}.get(nb, f"L{nb}")
            print(f"| {lab} | {r['rel_depth']:.2f} | **{r['top1']:.3f}** | "
                  f"{BAGEL[nb]:.3f} ({nlab}) |")
        for r in rows:
            if r["shuffled"]:
                print(f"| *layer {r['layer']}, deranged addresses* | "
                      f"{r['rel_depth']:.2f} | *{r['top1']:.3f}* | — |")
        print(f"| *untouched Janus* | — | *{JANUS_BASE:.3f}* | 0.036 |")
        print(f"| *Janus LoRA trained on generation* | — | *{JANUS_LORA:.3f}* | 0.724 |")


if __name__ == "__main__":
    main()
