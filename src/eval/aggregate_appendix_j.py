# Every table of App. J ("Additional controls") recomputed from results/. CPU only, no torch.
#   python -m src.eval.aggregate_appendix_j
#
# Table names are the LaTeX labels in the paper source. Means are over concept groups and brackets are
# bootstraps over groups, except for the GenEval loss, whose interval is a paired bootstrap over the
# 553 prompts (src/eval/aggregate_rebuttal_curve.py).
import json
import os
import random

import numpy as np

from src.eval.aggregate_rebuttal_curve import paired_ci, per_prompt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALL = [f"g{i}" for i in range(7)]
G3 = ALL[:3]


def load(*p):
    with open(os.path.join(REPO, "results", *p)) as f:
        return json.load(f)


def side(stage, key, which):
    """One group's mean over its eight concepts."""
    d = load(stage, f"{key}_eval_{which}.json")
    d, k = (d["generation"], "top1_hit_rate") if which == "gen" else (d["understanding"], "naming_4way")
    return float(np.mean([v[k] for v in d.values()]))


def over(groups, stage, pat, which):
    return [side(stage, pat.format(g=g), which) for g in groups]


def ci(xs, n=2000, seed=0):
    """Mean and 95% bootstrap interval over groups."""
    rnd = random.Random(seed)
    ms = sorted(float(np.mean([rnd.choice(xs) for _ in xs])) for _ in range(n))
    lo, hi = ms[int(.025 * n)], ms[int(.975 * n)]
    return f"{np.mean(xs):.3f} [{lo:.2f},{hi:.2f}]"


def decouple():
    print("\n== tab:decouple  anchor-only adapters restricted to the listed blocks, seven groups")
    rows = [(f"{max(0, r - 3)}-{r}", r, "rebuttal", f"dc_{{g}}_C4_r{r}") for r in (3, 7, 10, 14, 21, 26)]
    rows += [(str(r), r, "rebuttal", f"dc_{{g}}_C1_r{r}") for r in (3, 7, 10, 14, 21, 26)]
    rows += [("0-14", 14, "scale", "s_{g}_anconly_L14")]
    rows += [(f"{a}-14", 14, "rebuttal", f"dc_{{g}}_A_{a}-14_r14") for a in (7, 10, 14)]
    rows += [("0-10", "final" if r == -1 else r, "rebuttal", f"dc_{{g}}_B_0-10_r{r}")
             for r in (14, 21, 27, -1)]
    print(f"{'blocks':>8s} {'readout':>7s} | {'gen identity':20s} | und matching")
    for blocks, read, stage, pat in rows:
        print(f"{blocks:>8s} {read!s:>7s} | {ci(over(ALL, stage, pat, 'gen')):20s} | "
              f"{np.mean(over(ALL, stage, pat, 'und')):.3f}")


def carrier():
    print("\n== tab:carrierpm  U-inject on the shared expert at matched parameter counts, seven groups")
    print(f"{'carrier':14s} | und match | {'gen identity':20s} | cand. ranking | first sub-word")
    for name, stage, pat, cf in [("attn r32 20.2M", "scale", "s_{g}_und_attn", "und_attn"),
                                 ("mlp  r11 20.5M", "rebuttal", "pm_{g}_und_ffn_r11", "und_ffn_r11"),
                                 ("attn r96 60.5M", "rebuttal", "pm_{g}_und_attn_r96", "und_attn_r96"),
                                 ("mlp  r32 60.5M", "scale", "s_{g}_und_ffn", "und_ffn")]:
        c = [load("rebuttal", f"pm_{g}_{cf}_ctxfree.json") for g in ALL]
        print(f"{name:14s} | {np.mean(over(ALL, stage, pat, 'und')):9.3f} | "
              f"{ci(over(ALL, stage, pat, 'gen')):20s} | {np.mean([d['mean'] for d in c]):13.3f} | "
              f"{np.mean([d['mean_first_token'] for d in c]):.3f}")


def prod56():
    print("\n== tab:prod56  candidate ranking over all 56 names (chance 0.018 top-1, 0.089 top-5)")
    print(f"{'base model':28s} | {load('rebuttal', 'prod56_base.json')['mean']:.3f}")
    for name, tag in [("U-inject, shared+private", "und_both"), ("U-inject, shared attention", "und_attn"),
                      ("U-inject, shared MLP", "und_ffn"), ("G-inject", "gen_both"),
                      ("anchoring @ 14, alone", "anconly_L14")]:
        d = [load("rebuttal", f"prod56_{g}_{tag}.json") for g in ALL]
        t5 = np.mean([np.mean(list(x["ctxfree_naming_top5"].values())) for x in d])
        print(f"{name:28s} | {ci([x['mean'] for x in d])} | top-5 {t5:.3f}")


def geneval3():
    print("\n== tab:geneval3  identity and retained GenEval, checkpoint-curve runs (set B), g0-g2")
    base = load("rebuttal", "geneval_base.json")
    bp, b0 = per_prompt(base), base["overall"]
    for name, pat, steps in [("standard generative", "cv_{g}_g_all", (160, 320, 480, 640, 960)),
                             ("joint gen + und", "cv_{g}_j_all", (320, 640, 960)),
                             ("anchoring @ 14, alone", "cv_{g}_anconly_L14", (160, 320, 480)),
                             ("prior preservation", "pp_{g}_g_all", (320, 640, 960))]:
        for s in steps:
            key = f"{pat}_s{s}"
            m, lo, hi = paired_ci(bp, [per_prompt(load("rebuttal", f"geneval_{key.format(g=g)}.json"))
                                       for g in G3])
            print(f"{name:22s} {s:4d} | identity {np.mean(over(G3, 'rebuttal', key, 'gen')):.3f} | "
                  f"matching {np.mean(over(G3, 'rebuttal', key, 'und')):.3f} | GenEval {b0 + m:.3f} | "
                  f"loss {-100 * m / b0:4.1f}% [{-100 * hi / b0:.1f},{-100 * lo / b0:.1f}]")


    ti = [side("main", f"embed_{g}_gen", "gen") for g in G3]
    print(f"textual inversion (embeddings only)  identity {np.mean(ti):.3f} | GenEval unchanged by construction")


def genevalruns():
    print("\n== tab:genevalruns  the two sets of training runs behind the GenEval numbers")
    b0 = load("rebuttal", "geneval_base.json")["overall"]
    for name, step, g0, tag in [("standard generative", 960, "geneval_g_all_s960.json", "g_all_s960"),
                                ("joint gen + und", 640, "geneval_j_all_s640.json", "j_all_s640"),
                                ("anchoring @ 14, alone", 480, "geneval_a_gen_anconly_L14.json",
                                 "anconly_L14")]:
        btag = tag if tag.endswith(f"s{step}") else f"{tag}_s{step}"
        sets = {"A": [load("recipe", g0)] + [load("rebuttal", f"geneval_fg_{g}_{tag}.json")
                                             for g in ("g1", "g2")],
                "B": [load("rebuttal", f"geneval_cv_{g}_{btag}.json") for g in G3]}
        for k, ds in sets.items():
            v = [d["overall"] for d in ds]
            print(f"{name:22s} {step:4d} set {k} | " + " ".join(f"{x:.3f}" for x in v) +
                  f" | mean {np.mean(v):.3f} | loss {100 * (1 - np.mean(v) / b0):.1f}%")


def probe():
    print("\n== tab:probe  visual-address probes, range over blocks 0-10")
    d = load("rebuttal", "addr_probe.json")
    for host in ("bagel", "janus", "janus_vq", "omni", "lumina"):
        rows = [r for r in d[host]["rows"] if 0 <= r["block"] <= 10]

        def rng(pool, key):
            v = [r[key] for r in rows if r["pool"] == pool]
            return f"{min(v):.2f}-{max(v):.2f}"
        # the six readouts of the paper; `tokens` (random single positions) is a diagnostic only
        best = max(r["text_zs"] for r in rows if r["pool"] != "tokens")
        print(f"{host:9s} | identity mean {rng('mean', 'id_knn')} fg {rng('fg', 'id_knn')} | "
              f"category {rng('mean', 'cat_xfer')} | text mean {rng('mean', 'text_zs')} best {best:.2f}")


def vqpatch():
    print("\n== tab:vqpatch  the closed-form edit with alternative addresses, 12 concepts")
    for name, files in [("Janus SigLIP path L2", ["janusvq_siglip_L2"]),
                        ("Janus VQ path L0/2/3/5", [f"janusvq_vq_L{i}" for i in (0, 2, 3, 5)]),
                        ("Janus VQ path L2 deranged", ["janusvq_vq_L2shuffle"]),
                        ("Lumina foreground L4/8", [f"vqpatch_lumina_L{i}_fg" for i in (4, 8)]),
                        ("Omni foreground L3/7", [f"vqpatch_omni_L{i}_fg" for i in (3, 7)])]:
        print(f"{name:26s} | " + " / ".join(f"{load('rebuttal', f + '.json')['mean_top1']:.3f}"
                                            for f in files))
    floors = load("entry_arch", "summary_entry_arch.json")
    for host in ("janus", "lumina", "omni"):
        print(f"{host + ' base':26s} | {floors[host]['floor']:.3f}")
    for name, f in [("Janus", "janus_L2_a1_word"), ("Lumina", "lumina_L4_a1_word"),
                    ("Omni", "omni_L3_a1_word")]:
        print(f"{name + ' word target':26s} | {load('entry_arch', f + '.json')['mean_top1']:.3f}")


def attr():
    print("\n== tab:attr  attribute concepts, same-object 8-way retrieval (chance 0.125)")
    for name, tag in [("no edit", "base"), ("edit @ layer 0", "L0"), ("edit @ layer 3", "L3"),
                      ("edit @ layer 7", "L7"), ("edit @ layer 10", "L10"), ("edit @ layer 14", "L14"),
                      ("edit @ layer 3, deranged", "L3_shuf"), ("real-word description", "desc")]:
        d = load("rebuttal", f"attr16_{tag}.json")
        print(f"{name:26s} | CLIP {d['mean_top1_clip']:.3f} | DINOv2 {d['mean_top1_dino']:.3f}")


if __name__ == "__main__":
    for table in (decouple, carrier, prod56, geneval3, genevalruns, probe, vqpatch, attr):
        table()
