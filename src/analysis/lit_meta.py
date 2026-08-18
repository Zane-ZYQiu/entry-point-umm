# Zero-compute test of the paper's central prediction against published UMM ablations.
#
# The prediction. If cross-task transfer is a semantic-bottleneck effect -- only what is forced
# through a shared, modality-agnostic representation crosses -- then in real joint training the
# understanding side should benefit from a generation objective ONLY to the extent that the
# generation TARGET cannot be produced by modality-specific machinery. Pixel-level targets can;
# depth, segmentation and direction-only embedding targets cannot. So:
#
#   (P1) adding a pixel-level generation objective should give ~zero or negative understanding gain;
#   (P2) adding a semantic/structural generation target should give a positive one;
#   (P3) giving each task its own private visual pathway should protect the direct task without
#        creating synergy (it removes the pressure to share, it does not add a channel).
#
# These are checkable against ablations that other groups have already published, at scales we
# cannot reach, with no new compute. This module hard-codes the numbers, each tagged with paper,
# arXiv id and table, and computes the grouped deltas. Nothing here is our measurement; it is a
# consistency check on someone else's, and the reading of each contrast is stated explicitly so a
# reader can disagree with the interpretation while still trusting the arithmetic.
#
# Two honesty notes that belong in the paper next to the table:
#   * these are between-condition differences in single published runs, with no seeds and no CIs, so
#     individual deltas of ~1 point are not resolvable; only the sign pattern across contrasts is.
#   * every one of these ablations changes the OBJECTIVE SET, which also changes total gradient
#     signal and data. We read the *ordering* of the contrasts, not their absolute magnitudes.
#
#   python -m src.analysis.lit_meta --out results/lit/umm_ablation_meta.json

import argparse
import json
import os

# Benchmark answer format, for the secondary (format-selectivity) analysis. "closed" = the answer is
# selected from a supplied set or is yes/no; "open" = free-form text scored by a judge.
FORMAT = {
    "MMBench": "closed", "MMB": "closed", "SEED": "closed", "MMMU": "closed", "MMStar": "closed",
    "POPE": "closed", "Hallusion": "closed", "VSR": "closed", "RWQA": "closed",
    "RealworldQA": "closed", "MMVP": "closed", "SQA": "closed", "VStar": "closed",
    "AI2D": "closed", "MME": "closed", "VQAv2": "short", "GQA": "short", "TextVQA": "short",
    "ChartQA": "short", "General": "closed", "TextRead": "short",
    "MM-Vet": "open", "LLaVA-Bench": "open",
}

# Each entry: a contrast between two published conditions of the SAME paper, with the understanding
# benchmarks reported for both. `reading` says which of P1/P2/P3 the contrast speaks to.
CONTRASTS = [
    # ---- MetaMorph (arXiv 2412.14164), Table 3: identical data, only the visual-prediction loss
    # changes. The generation target is the vision encoder's own embeddings; L1 pins the full vector
    # (magnitude included), cosine constrains direction only. Closest thing in the literature to a
    # controlled "how modality-specific is the target" knob.
    dict(paper="MetaMorph", arxiv="2412.14164", table="Table 3",
         name="pixel-ish target: + visual prediction with L1 loss",
         reading="P1",
         base_label="VQA only", cond_label="+ non-VQA data, L1 loss",
         base={"MMBench": 73.11, "SEED": 69.96, "RealworldQA": 55.69, "MMVP": 41.33, "SQA": 80.39,
               "MMMU": 37.29, "VStar": 46.60, "ChartQA": 35.16, "TextVQA": 59.96},
         cond={"MMBench": 72.17, "SEED": 69.28, "RealworldQA": 57.25, "MMVP": 34.67, "SQA": 79.00,
               "MMMU": 34.00, "VStar": 45.55, "ChartQA": 32.40, "TextVQA": 60.17}),
    dict(paper="MetaMorph", arxiv="2412.14164", table="Table 3",
         name="semantic target: + visual prediction with cosine loss",
         reading="P2",
         base_label="VQA only", cond_label="+ non-VQA data, cosine loss",
         base={"MMBench": 73.11, "SEED": 69.96, "RealworldQA": 55.69, "MMVP": 41.33, "SQA": 80.39,
               "MMMU": 37.29, "VStar": 46.60, "ChartQA": 35.16, "TextVQA": 59.96},
         cond={"MMBench": 73.78, "SEED": 71.36, "RealworldQA": 55.03, "MMVP": 44.00, "SQA": 79.83,
               "MMMU": 35.29, "VStar": 47.64, "ChartQA": 36.60, "TextVQA": 59.79}),

    # ---- UniMRG (arXiv 2601.21406), Table 3 on Harmon-1.5B. Rows are CUMULATIVE additions of
    # objectives on top of understanding SFT (confirmed by the text: SFT destroys GenEval to 0.30,
    # the pixel row restores it to 83.86). So each successive row isolates one added target.
    dict(paper="UniMRG", arxiv="2601.21406", table="Table 3",
         name="pixel-level generation added to understanding SFT", reading="P1",
         base_label="+ Visual Understanding (SFT)", cond_label="+ Pixel Generation",
         base={"MMBench": 50.43, "MMVP": 60.00, "Hallusion": 47.95, "RWQA": 50.20, "VSR": 60.88},
         cond={"MMBench": 49.50, "MMVP": 61.00, "Hallusion": 47.11, "RWQA": 49.54, "VSR": 59.00},
         gen_base={"GenEval": 0.30, "DPG": 2.85}, gen_cond={"GenEval": 83.86, "DPG": 86.61}),
    dict(paper="UniMRG", arxiv="2601.21406", table="Table 3",
         name="depth (geometry) target added on top of pixel", reading="P2",
         base_label="+ Pixel Generation", cond_label="+ Depth Generation",
         base={"MMBench": 49.50, "MMVP": 61.00, "Hallusion": 47.11, "RWQA": 49.54, "VSR": 59.00},
         cond={"MMBench": 50.60, "MMVP": 62.00, "Hallusion": 48.26, "RWQA": 50.46, "VSR": 60.39},
         gen_base={"GenEval": 83.86, "DPG": 86.61}, gen_cond={"GenEval": 85.15, "DPG": 84.96}),
    dict(paper="UniMRG", arxiv="2601.21406", table="Table 3",
         name="segmentation (structure) target added on top of depth", reading="P2",
         base_label="+ Depth Generation", cond_label="+ Segmentation Generation",
         base={"MMBench": 50.60, "MMVP": 62.00, "Hallusion": 48.26, "RWQA": 50.46, "VSR": 60.39},
         cond={"MMBench": 52.23, "MMVP": 62.67, "Hallusion": 49.32, "RWQA": 51.90, "VSR": 61.21},
         gen_base={"GenEval": 85.15, "DPG": 84.96}, gen_cond={"GenEval": 85.26, "DPG": 85.27}),

    # ---- Janus (arXiv 2410.13848), Table 5. Exp B/C share one semantic tokenizer between the two
    # tasks; Exp D/E give understanding its own SigLIP encoder and generation its own VQ tokenizer.
    # Within each pair the only change is whether the generation objective is present.
    dict(paper="Janus", arxiv="2410.13848", table="Table 5 (Exp B vs C)",
         name="+ generation, SHARED visual tokenizer", reading="P1",
         base_label="Exp C: SE tokenizer, Und. only",
         cond_label="Exp B: SE tokenizer, Und. + Gen.",
         base={"POPE": 83.9, "MMB": 62.1, "SEED": 60.8, "MMMU": 27.5},
         cond={"POPE": 82.4, "MMB": 52.7, "SEED": 54.9, "MMMU": 26.6}),
    dict(paper="Janus", arxiv="2410.13848", table="Table 5 (Exp D vs E)",
         name="+ generation, DECOUPLED per-task encoders", reading="P3",
         base_label="Exp E: SigLIP, Und. only",
         cond_label="Exp D: SigLIP + VQ, Und. + Gen.",
         base={"POPE": 85.9, "MMB": 70.6, "SEED": 64.8, "MMMU": 28.8},
         cond={"POPE": 87.0, "MMB": 69.4, "SEED": 63.7, "MMMU": 30.5}),

    # ---- UniToken (arXiv 2504.04423), joint vs single-task at matched per-task data (10M each).
    dict(paper="UniToken", arxiv="2504.04423", table="Table 7 (UniToken rows)",
         name="joint vs understanding-only, 10M each", reading="P1",
         base_label="Und. only (10M)", cond_label="Joint (10M + 10M)",
         base={"General": 53.2, "TextRead": 50.1}, cond={"General": 53.3, "TextRead": 49.5},
         gen_base={"GenEval": 51.1, "T2I-CompBench++": 39.5},
         gen_cond={"GenEval": 49.4, "T2I-CompBench++": 39.4}),
    dict(paper="UniToken", arxiv="2504.04423", table="Table 7 (Chameleon rows)",
         name="joint vs understanding-only, 10M each (VQ backbone)", reading="P1",
         base_label="Und. only (10M)", cond_label="Joint (10M + 10M)",
         base={"General": 45.4, "TextRead": 28.7}, cond={"General": 45.6, "TextRead": 28.4},
         gen_base={"GenEval": 51.2, "T2I-CompBench++": 40.1},
         gen_cond={"GenEval": 31.1, "T2I-CompBench++": 26.0}),

    # ---- Liquid (arXiv 2412.04332), Table 4. Doubling T2I data in a heavily under-trained
    # 10M-per-task regime. Included as the strongest published positive case; MME is on a 2000-point
    # scale and is excluded from the mean so it cannot dominate.
    dict(paper="Liquid", arxiv="2412.04332", table="Table 4",
         name="+ 10M extra T2I data (data-scarce regime)", reading="P1",
         base_label="10M text / 10M gen / 10M und", cond_label="+ Add T2I (gen 20M)",
         base={"VQAv2": 60.7, "GQA": 51.3, "TextVQA": 39.2, "POPE": 75.9},
         cond={"VQAv2": 64.5, "GQA": 53.2, "TextVQA": 39.8, "POPE": 78.0},
         extra={"MME": (909.6, 1066.8)}),
]

# MetaMorph Table 5: understanding average as generation data grows, at two understanding-data
# budgets. Read as the saturation check -- the gain is a data-efficiency effect that disappears once
# the understanding side is well fed.
METAMORPH_RATIO = {
    "arxiv": "2412.14164", "table": "Table 5", "metric": "Image QA average",
    "vqa_1M": {"200k": 46.4, "500k": 48.2, "1M": 49.1, "2M": 49.9, "3M": 51.1, "4M": 51.4},
    "vqa_4M": {"200k": 53.8, "500k": 53.3, "1M": 54.2, "2M": 53.8, "3M": 54.3, "4M": 54.4},
}


def summarize(c):
    keys = [k for k in c["base"] if k in c["cond"]]
    deltas = {k: round(c["cond"][k] - c["base"][k], 2) for k in keys}
    mean = sum(deltas.values()) / len(deltas)
    out = dict(paper=c["paper"], arxiv=c["arxiv"], table=c["table"], name=c["name"],
               reading=c["reading"], base_label=c["base_label"], cond_label=c["cond_label"],
               n_benchmarks=len(keys), deltas=deltas, mean_delta=round(mean, 2),
               formats=sorted({FORMAT.get(k, "?") for k in keys}))
    if "gen_base" in c:
        out["gen_deltas"] = {k: round(c["gen_cond"][k] - c["gen_base"][k], 2)
                             for k in c["gen_base"] if k in c["gen_cond"]}
    if "extra" in c:
        out["excluded_from_mean"] = {k: round(v[1] - v[0], 2) for k, v in c["extra"].items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/lit/umm_ablation_meta.json")
    args = ap.parse_args()

    rows = [summarize(c) for c in CONTRASTS]
    by_reading = {}
    for r in rows:
        by_reading.setdefault(r["reading"], []).append(r["mean_delta"])
    grouped = {k: {"n_contrasts": len(v), "mean": round(sum(v) / len(v), 2),
                   "values": v} for k, v in sorted(by_reading.items())}

    ratio = dict(METAMORPH_RATIO)
    for k in ("vqa_1M", "vqa_4M"):
        vals = list(METAMORPH_RATIO[k].values())
        ratio[k + "_span"] = round(vals[-1] - vals[0], 2)

    result = {"contrasts": rows, "grouped_by_reading": grouped, "metamorph_ratio": ratio,
              "readings": {
                  "P1": "adding a pixel-level / modality-specific generation target: predicted ~0",
                  "P2": "adding a semantic or structural generation target: predicted > 0",
                  "P3": "decoupling the per-task visual pathway: predicted to protect the direct "
                        "task without creating synergy"}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)

    print("\n===== published UMM ablations, regrouped by what the generation target is =====")
    print(f"{'paper':10s} {'contrast':52s} {'read':5s} {'n':>2s} {'Δund':>7s}  {'Δgen':>22s}")
    for r in rows:
        g = ", ".join(f"{k} {v:+.1f}" for k, v in (r.get("gen_deltas") or {}).items())
        print(f"{r['paper']:10s} {r['name'][:52]:52s} {r['reading']:5s} {r['n_benchmarks']:>2d} "
              f"{r['mean_delta']:>+7.2f}  {g:>22s}")
    print("\ngrouped mean understanding delta:")
    for k, v in grouped.items():
        print(f"  {k}: {v['mean']:+.2f} over {v['n_contrasts']} contrasts  {v['values']}")
    print(f"\nMetaMorph saturation ({ratio['metric']}, generation data 200k -> 4M):")
    print(f"  understanding data 1M: {ratio['vqa_1M_span']:+.1f}")
    print(f"  understanding data 4M: {ratio['vqa_4M_span']:+.1f}")

    fmts = sorted({f for r in rows for f in r["formats"]})
    print(f"\nanswer formats present across all contrasts: {fmts}")
    print("  -> no published ablation in this set reports an OPEN-ended understanding benchmark "
          "(MM-Vet, LLaVA-Bench), so the format-selectivity prediction cannot be tested from the "
          "existing literature; it is stated as a prediction instead.")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
