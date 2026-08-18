# The entry-point curve on four architectures, on one relative-depth axis.
#
# Each host has its own floor (untouched model) and its own ceiling (a LoRA trained directly on
# generation), both measured by the four-architecture study BEFORE any of these patches existed, so
# a patch score can be read as a fraction of what training that same model recovers. Reporting the
# raw top-1 alone would confuse "this architecture is bad at these concepts" with "the patch does
# not work here" -- Janus's trained ceiling is 0.625 and Harmon's is 1.000, so the same 0.30 means
# very different things on the two.
#
# Depth is relative ((layer + 1) / n_layers) because the hosts are 24 and 28 blocks deep.
import argparse
import glob
import json
import os

# floor = untouched model, ceiling = LoRA trained directly on the generation side, each measured on
# the SAME concepts and bank as that host's sweep. `bank` is recorded because it differs: BAGEL's
# entry sweep is the paper's 8-concept group against a 24-wide bank (chance 0.042), the other three
# are the four-architecture study's 12 concepts against a 12-wide bank (chance 0.083). Raw top-1 is
# therefore NOT comparable across hosts; the floor/ceiling-normalised column is what to read.
REF = {
    "bagel":  {"n_layers": 28, "floor": 0.036, "ceiling": 0.724, "label": "BAGEL-7B-MoT",
               "sharing": 0.500, "bank": 24, "n_concepts": 8, "n_gen": 16},
    "janus":  {"n_layers": 24, "floor": 0.052, "ceiling": 0.625, "label": "Janus-Pro-1B",
               "sharing": 0.873, "bank": 12, "n_concepts": 12, "n_gen": 8},
    "showo2": {"n_layers": 28, "floor": 0.104, "ceiling": 0.927, "label": "Show-o2-1.5B",
               "sharing": 0.869, "bank": 12, "n_concepts": 12, "n_gen": 8},
    "harmon": {"n_layers": 28, "floor": 0.083, "ceiling": 1.000, "label": "Harmon-1.5B",
               "sharing": 1.000, "bank": 12, "n_concepts": 12, "n_gen": 4},
    # Hosts 5 and 6 have no LoRA-trained ceiling: training an adapter per model is a far larger job
    # than the patch, and the question they were added to answer does not need one. Their floors are
    # MEASURED at alpha=0 through the identical code path rather than assumed to be the chance line,
    # which matters -- Omni-Diffusion's untouched model scores 0.250 against a 0.083 chance, so any
    # site read against chance would look like a 3x win when it is exactly the floor.
    "omni":   {"n_layers": 28, "floor": 0.250, "ceiling": None, "label": "Omni-Diffusion-7B",
               "sharing": None, "bank": 12, "n_concepts": 12, "n_gen": 8},
    "lumina": {"n_layers": 32, "floor": 0.104, "ceiling": None, "label": "Lumina-DiMOO-8B",
               "sharing": None, "bank": 12, "n_concepts": 12, "n_gen": 8},
}

# The text-to-text positive control at each host's best shallow site: rotate the pseudo-name onto a
# REAL WORD's state through the identical code path. This is the reference that decides whether a
# flat depth curve is a fact about the host or a dead instrument.
WORD_CONTROL = {"janus": 0.625, "harmon": 0.167, "showo2": 0.094,
                "omni": 0.500, "lumina": 0.656}


def load_bagel(p="results/entry7g/summary_entry7g.json"):
    """BAGEL's closed-form curve, over all seven concept groups.

    This deliberately reads the SEVEN-GROUP sweep and not `results/entry/summary_entry.json`.
    The single-group curve put BAGEL's peak at layer 3 with 0.930; at 56 concepts the peak is
    layer 7 with 0.584 and layer 3 is the least reliable shallow site in the table (6/7 groups,
    the largest spread). Plotting the old curve next to the other five hosts -- which are single
    runs and therefore have no such correction available -- would flatter BAGEL by exactly the
    amount the scale-up removed, and would contradict Table~\\ref{tab:entry7g} in the same paper.
    """
    if not os.path.exists(p):
        return []
    sites = json.load(open(p)).get("sites", {})
    rows = []
    for lab, v in sites.items():
        d = v.get("identity_dino")
        if not d:
            continue
        rows.append({"layer": v["layer"], "rel": v["rel"], "top1": d["mean"],
                     "rel_norm": None, "cos": None, "n_apply": None})
    # layer 27 and the post-norm site share rel = 1.0; keep the post-norm one, which is the
    # endpoint every other host's "last block" column also reports.
    rows = [r for r in rows if not (r["layer"] == 27)]
    return sorted(rows, key=lambda r: r["rel"])


def rel_depth(layer, n_layers):
    if layer == -2:
        return 0.0                      # input embeddings
    if layer == -1:
        return 1.0                      # last block's output
    return (layer + 1) / n_layers


def load_arch(arch, res):
    rows = []
    for f in sorted(glob.glob(os.path.join(res, f"{arch}_L*.json"))):
        d = json.load(open(f))
        if d.get("shuffle") or float(d.get("alpha", 1.0)) != 1.0:
            continue                     # placebo / magnitude arms are reported separately
        # The real-word positive control runs at alpha=1 with no shuffle, so the two filters above
        # do NOT exclude it -- and it targets a real word, not the concept, so admitting it into
        # the visual curve would report the control as the host's peak (on Omni-Diffusion and
        # Lumina-DiMOO it is the single highest number). It was previously excluded only because
        # "<arch>_L3.json" sorts before "<arch>_L3_a1_word.json" and the de-duplication below keeps
        # the first row at each depth, which is luck, not a filter: at any site with no visual run
        # of its own the control would have been admitted outright. Exclude it by name.
        if os.path.basename(f).endswith("_word.json") or d.get("word_target"):
            continue
        rows.append({"layer": d["layer"],
                     "rel": rel_depth(d["layer"], d.get("n_layers") or REF[arch]["n_layers"]),
                     "top1": d["mean_top1"],
                     "rel_norm": d.get("delta_rel_norm"),
                     "cos": d.get("centred_cos"),
                     "n_apply": d.get("n_apply")})
    # `--layer 23` and `--layer -1` are the same site on a 24-block model; both were run as a free
    # determinism check and returned identical numbers, so keep one point per site for the curve.
    seen, uniq = set(), []
    for r in sorted(rows, key=lambda r: r["rel"]):
        if round(r["rel"], 6) in seen:
            continue
        seen.add(round(r["rel"], 6))
        uniq.append(r)
    return uniq


def extras(arch, res):
    """Placebo and magnitude arms, keyed for the controls table."""
    out = []
    for f in sorted(glob.glob(os.path.join(res, f"{arch}_L*.json"))):
        d = json.load(open(f))
        a = float(d.get("alpha", 1.0))
        if not d.get("shuffle") and a == 1.0:
            continue
        out.append({"layer": d["layer"], "shuffle": bool(d.get("shuffle")), "alpha": a,
                    "top1": d["mean_top1"], "rel_norm": d.get("delta_rel_norm")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/entry_arch")
    ap.add_argument("--janus_res", default="results/janus_entry")
    ap.add_argument("--out", default="results/entry_arch/summary_entry_arch.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    table = {}
    for arch in REF:
        res = args.janus_res if arch == "janus" else args.res
        rows = load_bagel() if arch == "bagel" else load_arch(arch, res)
        if not rows:
            continue
        peak = max(rows, key=lambda r: r["top1"])
        ref = REF[arch]
        table[arch] = {
            "label": ref["label"], "n_layers": ref["n_layers"], "sharing": ref["sharing"],
            "floor": ref["floor"], "ceiling": ref["ceiling"],
            "bank": ref["bank"], "n_concepts": ref["n_concepts"], "n_gen": ref["n_gen"],
            "curve": rows, "extras": extras(arch, res),
            "peak_layer": peak["layer"], "peak_rel": peak["rel"], "peak_top1": peak["top1"],
            # what fraction of the trained adapter's gain the patch recovers, floors subtracted
            "peak_frac_of_ceiling": (None if not ref["ceiling"] else
                                     (peak["top1"] - ref["floor"])
                                     / max(ref["ceiling"] - ref["floor"], 1e-9)),
            "above_floor": peak["top1"] > ref["floor"],
            "word_control": WORD_CONTROL.get(arch),
            "word_beats_floor": (None if WORD_CONTROL.get(arch) is None
                                 else WORD_CONTROL[arch] > ref["floor"]),
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(table, open(args.out, "w"), indent=2)

    for arch, t in table.items():
        sh = "n/a" if t["sharing"] is None else f"{t['sharing']:.3f}"
        cl = "n/a" if t["ceiling"] is None else f"{t['ceiling']:.3f}"
        print(f"\n=== {t['label']}  ({t['n_layers']} layers, sharing {sh}, "
              f"floor {t['floor']:.3f}, ceiling {cl})")
        print(f"{'site':>8s} {'rel':>6s} {'top1':>7s} {'|d|/|t|':>8s} {'cos':>6s}")
        for r in t["curve"]:
            site = {-2: "embed", -1: "final"}.get(r["layer"], f"L{r['layer']}")
            rn = f"{r['rel_norm']:.3f}" if r["rel_norm"] is not None else "  -  "
            cs = f"{r['cos']:.3f}" if r["cos"] is not None else "  -  "
            print(f"{site:>8s} {r['rel']:6.2f} {r['top1']:7.3f} {rn:>8s} {cs:>6s}")
        frac = ("" if t["peak_frac_of_ceiling"] is None
                else f" = {100*t['peak_frac_of_ceiling']:.0f}% of the trained gain")
        if t["word_control"] is None:
            wc = ""
        else:
            ratio = t["word_control"] / max(t["floor"], 1e-9)
            verdict = ("dead" if ratio < 1.2 else "weak" if ratio < 2.0 else "WORKS")
            wc = (f" | word control {t['word_control']:.3f}"
                  f" = {ratio:.1f}x floor ({verdict})")
        print(f"  peak: {t['peak_top1']:.3f} at rel {t['peak_rel']:.2f}{frac}"
              f"{'' if t['above_floor'] else '   *** AT OR BELOW FLOOR ***'}{wc}")
        for e in t["extras"]:
            kind = "deranged" if e["shuffle"] else f"alpha={e['alpha']:g}"
            print(f"  [{kind}] L{e['layer']}: {e['top1']:.3f}")

    if args.md:
        print("\n--- markdown ---\n")
        print("| architecture | sharing | peak rel. depth | peak top-1 | floor | ceiling "
              "| % of trained gain |")
        print("|---|---|---|---|---|---|---|")
        for arch, t in table.items():
            print(f"| {t['label']} | {t['sharing']:.3f} | {t['peak_rel']:.2f} "
                  f"| {t['peak_top1']:.3f} | {t['floor']:.3f} | {t['ceiling']:.3f} "
                  f"| {100*t['peak_frac_of_ceiling']:.0f}% |")


if __name__ == "__main__":
    main()
