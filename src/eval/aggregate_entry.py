# The entry-point sweep: what does satisfying the alignment objective PERFECTLY actually buy?
#
# Semantic Anchoring at layer 14 installs a concept in both modalities with no task loss; the same
# objective at the final norm gives floor on both. The obvious deflationary reading is that the
# anchor is doing textual inversion at depth -- placing the name's state where the image's state
# already lives -- in which case no weight update is needed and the paper is about WHERE
# conditioning enters, not about changing computation.
#
# These runs test that with the cheapest possible intervention. Every weight is frozen. One vector
# per concept -- the same 8 x 3584 at every depth -- is added to the residual stream at one site,
# solved in CLOSED FORM so that the name's centred state lands exactly on the image address. The
# anchoring loss is 0.0000 at every depth: the address probe is pinned at ceiling everywhere by
# construction. Only capability is free to move.
#
# So this table reads as: perfect alignment, held constant, versus what the model can then do.
#
#   python -m src.eval.aggregate_entry
import argparse
import glob
import json
import os
import re

import numpy as np

UND = ("understanding", "naming_4way")
GEN = ("generation", "top1_hit_rate")

ORDER = ["embed", "L0", "L3", "L7", "L10", "L12", "L14", "L17", "L21", "L24", "L25", "L26", "L27",
         "final"]
PRETTY = {"embed": "input embeddings", "final": "after final norm"}
# controls: same machinery, deliberately broken in one way each
CTRL = {"ti_L3_shuf": "layer 3, DERANGED addresses (same size, wrong concept)",
        "ti_L7_shuf": "layer 7, DERANGED addresses (same size, wrong concept)",
        "ti_L7_q": "layer 7, quarter-magnitude patch",
        "ti_L24_q": "layer 24, quarter-magnitude patch"}


def col(d, key, metric):
    if not d or key not in d:
        return []
    b = d[key]
    return [b[k][metric] for k in sorted(b) if b[k].get(metric) == b[k].get(metric)]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/entry")
    ap.add_argument("--ref", default="results/anchor",
                    help="where the LoRA-based anchor runs live, for the weights-vs-activations row")
    ap.add_argument("--var", default="results/variance")
    ap.add_argument("--out", default="results/entry/summary_entry.json")
    ap.add_argument("--md", action="store_true", help="also emit the paper table in markdown")
    args = ap.parse_args()
    from src.eval.metrics import bootstrap_ci

    rows = {}
    for p in sorted(glob.glob(f"{args.res}/ti_*_eval_*.json")):
        m = re.match(r"ti_(.+)_eval_(und|gen)\.json", os.path.basename(p))
        if not m:
            continue
        tag, side = m.group(1), m.group(2)
        key, metric = (UND if side == "und" else GEN)
        vals = col(load(p), key, metric)
        if vals:
            rows.setdefault(tag, {})[side] = vals

    def mean_ci(vals):
        return bootstrap_ci(vals)

    out = {"closed_form": {}, "learned": {}, "reference": {}}
    print("\n===== entry-point sweep: the alignment objective solved EXACTLY at each depth =====")
    print("all weights frozen; one vector per concept (8 x 3584); anchor loss 0.0000 everywhere\n")
    print(f"{'entry point':<24}{'und naming':>22}{'gen identity':>22}")
    print("-" * 68)
    for tag in ORDER:
        if tag not in rows:
            continue
        r = rows[tag]
        cells = []
        for side in ("und", "gen"):
            if side in r:
                mu, lo, hi = mean_ci(r[side])
                cells.append(f"{mu:.3f} [{lo:.2f},{hi:.2f}]")
                out["closed_form"].setdefault(tag, {})[side] = {"mean": mu, "lo": lo, "hi": hi,
                                                                "per_concept": r[side]}
            else:
                cells.append("--")
        print(f"{PRETTY.get(tag, 'output of layer ' + tag[1:]):<24}{cells[0]:>22}{cells[1]:>22}")

    print(f"\n{'learned (480 steps)':<24}{'und naming':>22}{'gen identity':>22}")
    print("-" * 68)
    for tag in sorted(t for t in rows if t.endswith("_learned")):
        r, cells = rows[tag], []
        for side in ("und", "gen"):
            if side in r:
                mu, lo, hi = mean_ci(r[side])
                cells.append(f"{mu:.3f} [{lo:.2f},{hi:.2f}]")
                out["learned"].setdefault(tag, {})[side] = {"mean": mu, "lo": lo, "hi": hi,
                                                            "per_concept": r[side]}
            else:
                cells.append("--")
        print(f"{tag.replace('_learned', ''):<24}{cells[0]:>22}{cells[1]:>22}")

    print(f"\n{'controls':<24}{'und naming':>22}{'gen identity':>22}")
    print("-" * 68)
    for tag, label in CTRL.items():
        key_tag = tag[3:]                      # rows are keyed without the 'ti_' prefix
        r = rows.get(key_tag)
        if not r:
            continue
        cells = []
        for side in ("und", "gen"):
            if side in r:
                mu, lo, hi = mean_ci(r[side])
                cells.append(f"{mu:.3f} [{lo:.2f},{hi:.2f}]")
                out.setdefault("controls", {}).setdefault(key_tag, {})[side] = {
                    "mean": mu, "lo": lo, "hi": hi, "label": label}
            else:
                cells.append("--")
        print(f"{label:<24}{cells[0]:>22}{cells[1]:>22}")

    # the row that decides the reading: SAME objective, SAME depth, weights instead of activations
    print(f"\n{'same objective on WEIGHTS':<24}{'und naming':>22}{'gen identity':>22}")
    print("-" * 68)
    refs = {"LoRA anchor-only L14": "a_gen_anconly_L14*_eval_",
            "LoRA anchor-only final": "a_gen_anconly_final*_eval_",
            "LoRA anchor+task L14": "a_gen_anc_L14_seed*_eval_",
            "LoRA anchor+task final": "a_gen_anc_Lfinal_seed*_eval_"}
    for label, pat in refs.items():
        cells = []
        for side in ("und", "gen"):
            key, metric = (UND if side == "und" else GEN)
            per_run = [np.mean(col(load(p), key, metric))
                       for p in sorted(glob.glob(f"{args.ref}/{pat}{side}.json"))
                       if col(load(p), key, metric)]
            if per_run:
                cells.append(f"{np.mean(per_run):.3f} (n={len(per_run)})")
                out["reference"].setdefault(label, {})[side] = {
                    "mean": float(np.mean(per_run)), "per_run": [float(x) for x in per_run]}
            else:
                cells.append("--")
        print(f"{label:<24}{cells[0]:>22}{cells[1]:>22}")

    # floors, so "weak signal" and "no signal" are distinguishable
    print(f"\n{'untouched model':<24}{'und naming':>22}{'gen identity':>22}")
    print("-" * 68)
    base = {}
    for side, pat in (("und", "C0_und.json"), ("gen", "C0_gen.json")):
        d = load(os.path.join("results/main", pat))
        key, metric = (UND if side == "und" else GEN)
        vals = col(d, key, metric)
        if vals:
            base[side] = float(np.mean(vals))
    print(f"{'(24 concepts)':<24}{base.get('und', float('nan')):>22.3f}"
          f"{base.get('gen', float('nan')):>22.3f}")
    out["floor"] = base

    if args.md:
        def cell(rec):
            return (f"{rec['mean']:.3f} [{rec['lo']:.2f}, {rec['hi']:.2f}]"
                    if rec else "—")
        print("\n<!-- TABLE21 -->\n")
        print("| where the vector enters | und naming | gen identity |")
        print("|---|---|---|")
        for tag in ORDER:
            r = out["closed_form"].get(tag)
            if not r:
                continue
            name = PRETTY.get(tag, f"output of layer {tag[1:]}")
            print(f"| {name} | {cell(r.get('und'))} | {cell(r.get('gen'))} |")
        for tag, r in sorted(out["learned"].items()):
            base = tag.replace("_learned", "")
            name = PRETTY.get(base, f"output of layer {base[1:]}")
            print(f"| *{name}, learned 480 steps* | *{cell(r.get('und'))}* | *{cell(r.get('gen'))}* |")
        for label, r in out["reference"].items():
            u = r.get("und", {}).get("mean")
            g = r.get("gen", {}).get("mean")
            n = len(r.get("und", {}).get("per_run", []) or r.get("gen", {}).get("per_run", []))
            print(f"| **{label}** (n={n}) | **{u:.3f}** | **{g:.3f}** |"
                  if u is not None and g is not None else "")
        fl = out["floor"]
        print(f"| untouched model | {fl.get('und', float('nan')):.3f} | "
              f"{fl.get('gen', float('nan')):.3f} |")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
