# Orchestrates the full cross-task-transfer experiment matrix on a local GPU pool.
# Each "job" is one shell command pinned to a single GPU (CUDA_VISIBLE_DEVICES),
# with prerequisite jobs (train before eval, build before train). A simple pool
# scheduler runs up to len(gpus) GPU-jobs concurrently; CPU jobs (data build) run
# without holding a GPU slot. Every job is idempotent — skipped if its output marker
# already exists — so the whole matrix is resumable after interruption.
#
# Stages (compose the paper's experiments; run independently):
#   main       : C0 baseline + 3 groups x {gen,und} inject (placement=both), eval both sides
#   controls   : C2 text-only inject x3 groups + C3 name-shuffle x1 group
#   placement  : RQ4 LoRA-placement ablation on group 0 ({gen,und,both,attn} x {gen,und})
#   datasize   : data-size curve on group 0 (10/30/60 imgs x {gen,und})
#
#   python -m src.experiments.run_matrix --stage main --gpus 0,1,2,3,4,5,6,7
import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONCEPTS = os.path.join(REPO, "data", "concepts_real")
# child jobs must run in the same interpreter as the scheduler (the `concept` env owns peft/torch);
# a bare "python" resolves to conda base in non-login shells and fails on `import peft`.
PY = sys.executable or "python"
CLIP_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14")

# ---- concept groups (3 x 8) --------------------------------------------------
REG = json.load(open(os.path.join(CONCEPTS, "registry.json")))
ALL_NAMES = list(REG.keys())
GROUPS = {f"g{i}": ALL_NAMES[i * 8:(i + 1) * 8] for i in range(len(ALL_NAMES) // 8)}
# The bank stays the ORIGINAL 24 concepts even after the pool grew to 56. Every number published so
# far is a 24-way retrieval; widening the bank would quietly make the task harder and put the new
# runs on a different axis from the old ones. The scale stage builds its own 24-wide per-group bank
# (see bank_for) so that all seven groups are measured at exactly this difficulty.
BANK = ALL_NAMES[:24]

EPOCHS = {"gen": 3, "und": 4, "text": 4, "joint": 3}


class Job:
    def __init__(self, jid, cmd, produces, deps=None, needs_gpu=True):
        self.jid = jid
        self.cmd = cmd                 # list[str]
        self.produces = produces       # path whose existence => already done
        self.deps = deps or []
        self.needs_gpu = needs_gpu
        self.done = os.path.exists(produces) and os.path.getsize(produces) > 0


# ---- command builders --------------------------------------------------------
def c_build(names, direction, out_dir):
    return [PY, "-m", "src.data_build.build_datasets", "--concepts_root", CONCEPTS,
            "--names", *names, "--direction", direction, "--out_dir", out_dir]


def c_build_shuffle(names, out_dir, seed):
    # C3: build U-inject data then shuffle name<->image via a flag (see build_datasets).
    return [PY, "-m", "src.data_build.build_datasets", "--concepts_root", CONCEPTS,
            "--names", *names, "--direction", "und", "--out_dir", out_dir,
            "--shuffle_names", "--seed", str(seed)]


def c_train(direction, build_meta, placement, out_dir, extra=None, train_mode="lora", lr="1e-4",
            build_meta_und=None):
    cmd = [PY, "-m", "src.train.lora_finetune", "--direction", direction,
           "--build_meta", build_meta, "--placement", placement,
           "--train_mode", train_mode, "--rank", "32", "--alpha", "64", "--lr", lr,
           "--epochs", str(EPOCHS[direction]), "--warmup_steps", "20",
           "--expected_num_tokens", "4096", "--max_num_tokens", "8192",
           "--out_dir", out_dir, "--gpu", "0", "--log_every", "20"]
    if direction in ("gen", "joint"):
        cmd += ["--gen_max_size", "512", "--gen_min_size", "512"]
    if build_meta_und:
        cmd += ["--build_meta_und", build_meta_und]
    if extra:
        cmd += extra
    return cmd


def stage_embed(runs, ckpt, res):
    # C4 embedding-only control: freeze all, train only input token embeddings
    # (textual-inversion style, higher LR), 3 groups x {gen,und}, eval both sides.
    jobs = []
    for g, names in GROUPS.items():
        for d in ("gen", "und"):
            bm = f"{runs}/{g}_{d}/build_meta.json"
            jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                            bm, needs_gpu=False))
            ck = f"{ckpt}/{g}_{d}_embed"
            jobs.append(Job(f"train_{g}_{d}_embed",
                            c_train(d, bm, "both", ck, train_mode="embed", lr="1e-3"),
                            f"{ck}/embed_state.pt", deps=[f"build_{g}_{d}"]))
            for side in ("und", "gen"):
                out = f"{res}/embed_{g}_{d}_eval_{side}.json"
                jobs.append(Job(f"eval_embed_{g}_{d}_{side}",
                                c_eval(names, side, out, lora_dir=ck),
                                out, deps=[f"train_{g}_{d}_embed"]))
    return jobs


def c_eval(names, side, out, lora_dir=None, n_gen=16, bank=None, clip=False):
    cmd = [PY, "-m", "src.eval.run_eval", "--concepts_root", CONCEPTS,
           "--names", *names, "--bank_names", *(bank or BANK), "--sides", side,
           "--out", out, "--gpu", "0", "--n_gen", str(n_gen), "--seed", "0"]
    if lora_dir:
        cmd += ["--lora_dir", lora_dir]
    if clip:
        # Score the SAME generated images under a second, architecturally independent vision
        # encoder. Identity is a retrieval hit rate, so it inherits whatever similarity structure
        # the encoder imposes; a curve that only exists under DINOv2 is a fact about DINOv2.
        cmd += ["--clip_path", CLIP_PATH]
    return cmd


def c_preserve(out, ref_cache, lora_dir=None, save_ref=False):
    cmd = [PY, "-m", "src.eval.eval_gen_preservation", "--out", out,
           "--ref_cache", ref_cache, "--gpu", "0"]
    if save_ref:
        cmd += ["--save_ref"]
    if lora_dir:
        cmd += ["--lora_dir", lora_dir]
    return cmd


def c_recontext(names, out, lora_dir=None, n_gen=4):
    cmd = [PY, "-m", "src.eval.eval_recontext", "--concepts_root", CONCEPTS,
           "--names", *names, "--bank_names", *BANK, "--out", out,
           "--n_gen", str(n_gen), "--gpu", "0", "--seed", "0"]
    if lora_dir:
        cmd += ["--lora_dir", lora_dir]
    return cmd


# budget sweeps for the method stage. The main experiment gave the und arm 3200 steps and the gen
# arm 480 (both derived from epochs x samples, and the und data has several QA pairs per image), so
# "understanding-side injection is cheaper" is NOT established by the main runs — at those settings
# the und arm costs several times MORE wall-clock. The method claim therefore has to be made at
# MATCHED COMPUTE, which is what this sweep measures: identity fidelity as a function of measured
# wall-clock, one curve per injection side.
METHOD_GEN_STEPS = [160, 480, 960]
METHOD_UND_STEPS = [160, 480, 1600, 3200]
METHOD_HYBRID = [("u480", 480, 60), ("u480", 480, 160)]  # (und ckpt tag, und steps, gen polish)
# the heavier probes (recontextualisation, generator preservation) run only on the conditions the
# paper's tables actually compare, not on every budget point
METHOD_DEEP = ["base", "gen_s480", "und_s480", "und_s3200", "hyb_u480_g160"]


# ---- stage graphs ------------------------------------------------------------
def stage_main(runs, ckpt, res):
    jobs = []
    # C0 baseline (base model) once over all 24 concepts, both sides.
    jobs.append(Job("c0_und", c_eval(ALL_NAMES, "und", f"{res}/C0_und.json"),
                    f"{res}/C0_und.json"))
    jobs.append(Job("c0_gen", c_eval(ALL_NAMES, "gen", f"{res}/C0_gen.json"),
                    f"{res}/C0_gen.json"))
    for g, names in GROUPS.items():
        for d in ("gen", "und"):
            bm = f"{runs}/{g}_{d}/build_meta.json"
            jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                            bm, needs_gpu=False))
            ck = f"{ckpt}/{g}_{d}_both"
            jobs.append(Job(f"train_{g}_{d}", c_train(d, bm, "both", ck),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
            # eval both sides of the injected model
            for side in ("und", "gen"):
                out = f"{res}/{g}_{d}_eval_{side}.json"
                jobs.append(Job(f"eval_{g}_{d}_{side}",
                                c_eval(names, side, out, lora_dir=ck),
                                out, deps=[f"train_{g}_{d}"]))
    return jobs


def stage_controls(runs, ckpt, res):
    jobs = []
    # C2 text-only injection per group, eval both sides (isolates language shortcut).
    for g, names in GROUPS.items():
        bm = f"{runs}/{g}_text/build_meta.json"
        jobs.append(Job(f"build_{g}_text", c_build(names, "text", f"{runs}/{g}_text"),
                        bm, needs_gpu=False))
        ck = f"{ckpt}/{g}_text_both"
        jobs.append(Job(f"train_{g}_text", c_train("text", bm, "both", ck),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_text"]))
        for side in ("und", "gen"):
            out = f"{res}/{g}_text_eval_{side}.json"
            jobs.append(Job(f"eval_{g}_text_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_{g}_text"]))
    # C3 name-shuffle control on g0 (U-inject with mismatched names): both-side eval
    # should stay at chance if gains are real (not training artifacts).
    g, names = "g0", GROUPS["g0"]
    bm = f"{runs}/{g}_shuf/build_meta.json"
    jobs.append(Job(f"build_{g}_shuf", c_build_shuffle(names, f"{runs}/{g}_shuf", 123),
                    bm, needs_gpu=False))
    ck = f"{ckpt}/{g}_shuf_both"
    jobs.append(Job(f"train_{g}_shuf", c_train("und", bm, "both", ck),
                    f"{ck}/lora_state.pt", deps=[f"build_{g}_shuf"]))
    for side in ("und", "gen"):
        out = f"{res}/{g}_shuf_eval_{side}.json"
        jobs.append(Job(f"eval_{g}_shuf_{side}", c_eval(names, side, out, lora_dir=ck),
                        out, deps=[f"train_{g}_shuf"]))
    return jobs


def stage_placement(runs, ckpt, res):
    # RQ4 mechanism: vary LoRA placement on group 0, both inject directions.
    jobs = []
    g, names = "g0", GROUPS["g0"]
    for d in ("gen", "und"):
        bm = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                        bm, needs_gpu=False))
        for p in ("gen", "und", "both", "attn"):
            ck = f"{ckpt}/{g}_{d}_{p}"
            jobs.append(Job(f"train_{g}_{d}_{p}", c_train(d, bm, p, ck),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
            # cross-direction eval is the interesting one; also eval direct side.
            for side in ("und", "gen"):
                out = f"{res}/plc_{g}_{d}_{p}_eval_{side}.json"
                jobs.append(Job(f"eval_plc_{g}_{d}_{p}_{side}",
                                c_eval(names, side, out, lora_dir=ck),
                                out, deps=[f"train_{g}_{d}_{p}"]))
    return jobs


def stage_datasize(runs, ckpt, res):
    # data-size curve on group 0: cap #train imgs per concept via build flag.
    jobs = []
    g, names = "g0", GROUPS["g0"]
    for n_img in (10, 30, 60):
        for d in ("gen", "und"):
            out_dir = f"{runs}/{g}_{d}_n{n_img}"
            bm = f"{out_dir}/build_meta.json"
            cmd = c_build(names, d, out_dir) + ["--max_train_imgs", str(n_img)]
            jobs.append(Job(f"build_{g}_{d}_n{n_img}", cmd, bm, needs_gpu=False))
            ck = f"{ckpt}/{g}_{d}_n{n_img}_both"
            jobs.append(Job(f"train_{g}_{d}_n{n_img}", c_train(d, bm, "both", ck),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}_n{n_img}"]))
            # only the cross side matters for the transfer curve, but eval both.
            for side in ("und", "gen"):
                out = f"{res}/ds_{g}_{d}_n{n_img}_eval_{side}.json"
                jobs.append(Job(f"eval_ds_{g}_{d}_n{n_img}_{side}",
                                c_eval(names, side, out, lora_dir=ck),
                                out, deps=[f"train_{g}_{d}_n{n_img}"]))
    return jobs


def stage_method(runs, ckpt, res):
    """Cheap-Side Injection: cost-quality frontier + generator preservation + recontextualisation.

    Everything runs on group 0 (8 concepts) against the 24-way retrieval bank, so the numbers line
    up with the main experiment's C0 baseline and direct upper bound.
    """
    jobs = []
    g, names = "g0", GROUPS["g0"]
    ref_cache = f"{res}/preserve_base_feats.npz"
    conditions = {}   # tag -> (ckpt_dir or None, dep job id or None)

    for d, steps_list in (("gen", METHOD_GEN_STEPS), ("und", METHOD_UND_STEPS)):
        bm = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                        bm, needs_gpu=False))
        for s in steps_list:
            tag, ck = f"{d}_s{s}", f"{ckpt}/m_{g}_{d}_s{s}"
            jobs.append(Job(f"train_m_{tag}",
                            c_train(d, bm, "both", ck, extra=["--max_steps", str(s)]),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
            conditions[tag] = (ck, f"train_m_{tag}")

    # hybrid: cheap understanding-side injection, then a short generation-side polish warm-started
    # from it (--init_lora). This is the tunable middle of the frontier.
    for _, u_steps, g_steps in METHOD_HYBRID:
        tag = f"hyb_u{u_steps}_g{g_steps}"
        ck = f"{ckpt}/m_{g}_{tag}"
        u_ck = f"{ckpt}/m_{g}_und_s{u_steps}"
        jobs.append(Job(f"train_m_{tag}",
                        c_train("gen", f"{runs}/{g}_gen/build_meta.json", "both", ck,
                                extra=["--max_steps", str(g_steps), "--init_lora", u_ck]),
                        f"{ck}/lora_state.pt", deps=[f"train_m_und_s{u_steps}"]))
        conditions[tag] = (ck, f"train_m_{tag}")

    # generation-side identity for every budget point (n_gen=16 matches the main experiment)
    for tag, (ck, dep) in conditions.items():
        out = f"{res}/m_{tag}_eval_gen.json"
        jobs.append(Job(f"eval_m_{tag}_gen", c_eval(names, "gen", out, lora_dir=ck),
                        out, deps=[dep]))

    # base-model reference for generator drift MUST be produced before any comparison run reads it
    base_pres = f"{res}/preserve_base.json"
    jobs.append(Job("preserve_base", c_preserve(base_pres, ref_cache, save_ref=True), base_pres))
    jobs.append(Job("recontext_base", c_recontext(names, f"{res}/recontext_base.json"),
                    f"{res}/recontext_base.json"))

    for tag in METHOD_DEEP:
        if tag == "base":
            continue
        ck, dep = conditions[tag]
        out_p = f"{res}/preserve_{tag}.json"
        jobs.append(Job(f"preserve_{tag}", c_preserve(out_p, ref_cache, lora_dir=ck),
                        out_p, deps=[dep, "preserve_base"]))
        out_r = f"{res}/recontext_{tag}.json"
        jobs.append(Job(f"recontext_{tag}", c_recontext(names, out_r, lora_dir=ck),
                        out_r, deps=[dep]))
    return jobs


# RQ6: constant-budget capacity allocation between the two MoT experts. r_und + r_gen == 32 for
# every point, so the trainable parameter count is identical along the sweep and the only thing
# that changes is WHICH expert may store the concept.
CAPACITY_ALLOC = [(32, 0), (24, 8), (16, 16), (8, 24), (0, 32)]
# Essential control the constant-budget line cannot supply by itself: along the sweep the text
# expert loses capacity at the same time the generation expert gains it, so a falling transfer
# curve is confounded with "the text expert ran out of rank". These runs shrink the text expert
# ALONE (r_gen = 0, total budget therefore not held fixed). If transfer stays high at r_und = 4,
# the sweep's decline is caused by the generation expert absorbing the concept, not by text-side
# starvation. Only the G-inject direction is run, since that is where the claim lives.
CAPACITY_UND_ONLY = [4, 8, 16, 24]
# The decisive contrast for "does a private store DIVERT knowledge, or merely fail to hold it?".
# Along the constant-budget sweep the shared rank shrinks as the private rank grows, so the two
# effects are entangled. Here the SHARED rank is pinned at 32 -- exactly the (32,0) baseline -- and
# only the generation expert grows, to 2x and 4x the shared branch. Shared capacity is therefore
# constant by construction, so any change in cross-task transfer is attributable to the private
# branch alone. Siloing predicts direct rises while cross falls below the (32,0) baseline;
# a render-only private branch predicts direct rises (or not) with cross unchanged.
CAPACITY_GEN_EXCESS = [(32, 64), (32, 128)]


def stage_capacity(runs, ckpt, res, group="g0"):
    jobs = []
    g, names = group, GROUPS[group]
    specs = []   # (direction, r_und, r_gen, total)
    for d in ("gen", "und"):
        for ru, rg in CAPACITY_ALLOC:
            specs.append((d, ru, rg, 32))
    for ru in CAPACITY_UND_ONLY:
        specs.append(("gen", ru, 0, ru))
    for ru, rg in CAPACITY_GEN_EXCESS:
        specs.append(("gen", ru, rg, ru + rg))

    for d in ("gen", "und"):
        bm = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                        bm, needs_gpu=False))
    for d, ru, rg, tot in specs:
        # the group goes into the job id as well as the paths: log files are named after the job id,
        # so a g1 replication launched alongside the g0 run would otherwise overwrite g0's logs.
        tag = f"{g}_{d}_u{ru}g{rg}r{tot}"
        ck = f"{ckpt}/cap_{tag}"
        jobs.append(Job(f"train_cap_{tag}",
                        c_train(d, f"{runs}/{g}_{d}/build_meta.json", "both", ck,
                                extra=["--rank", str(tot), "--alpha", str(2 * tot),
                                       "--rank_und", str(ru), "--rank_gen", str(rg)]),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
        for side in ("und", "gen"):
            out = f"{res}/cap_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_cap_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_cap_{tag}"]))
    return jobs


def stage_substrate(runs, ckpt, res):
    """Which part of the SHARED expert carries transfer: its attention or its MLP?

    The placement ablation already contains a striking dissociation that its own table does not
    surface: U-inject restricted to attention projections learns the direct task *perfectly*
    (naming 1.000) and yet transfers nothing (retrieval 0.047 against a 0.016 floor), while the
    same budget on the full text expert transfers 0.531. So "it learned the concept" and "the
    concept became available to the other task" come apart, and they come apart inside the shared
    parameters. That row mixes both experts' attention, though. These four runs separate the shared
    expert's own attention (`attn_und`) from its own MLP (`ffn_und`), which is the comparison the
    claim actually needs.
    """
    jobs = []
    g, names = "g0", GROUPS["g0"]
    for d in ("gen", "und"):
        bm = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"), bm, needs_gpu=False))
        for p in ("attn_und", "ffn_und"):
            ck = f"{ckpt}/sub_{g}_{d}_{p}"
            jobs.append(Job(f"train_sub_{g}_{d}_{p}", c_train(d, bm, p, ck),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
            for side in ("und", "gen"):
                out = f"{res}/sub_{g}_{d}_{p}_eval_{side}.json"
                jobs.append(Job(f"eval_sub_{g}_{d}_{p}_{side}",
                                c_eval(names, side, out, lora_dir=ck), out,
                                deps=[f"train_sub_{g}_{d}_{p}"]))
    return jobs


# ---- the method, as a recipe with the baselines a practitioner would actually use ----------------
# The mechanism makes two design choices, and each is tested against the thing people do today:
#   SIDE      : write the concept from the understanding side. CE gradients on text tokens land
#               directly in the shared expert; the rectified-flow objective spends most of its
#               gradient on a private renderer that cannot hold a concept anyway (Table 4: the
#               generation expert reaches 0.117 on its OWN task with the same budget).
#   SUBSTRATE : spend the adapter budget on the shared expert's MLP, not on every linear layer.
#               Attention-only injection learns the direct task perfectly and exports nothing
#               (1.000 direct / 0.047 cross), so attention rank buys direct-task fit, not export.
# Baselines: `g_all` is DreamBooth-style single-side generation training; `j_all` is joint
# generation+understanding training, the obvious way to get a concept usable on both sides;
# `u_r12` is all-linear at the rank whose parameter count matches ffn_und@r32 (60.5M), so the
# substrate claim cannot be explained by "ours simply trains fewer/more parameters".
# (tag, direction, placement, rank, steps, init_from_tag)
RECIPE_RUNS = [
    ("g_all_s160", "gen", "both", 32, 160, None),
    ("g_all_s480", "gen", "both", 32, 480, None),
    ("g_all_s960", "gen", "both", 32, 960, None),
    ("j_all_s320", "joint", "both", 32, 320, None),
    ("j_all_s640", "joint", "both", 32, 640, None),
    ("j_all_s1280", "joint", "both", 32, 1280, None),
    # joint training with the budget confined to the shared expert's MLP. If what transfers is
    # shared COMPUTATION rather than shared representation (§4.12), this should be the best cell in
    # the table: both tasks' gradients, landing only where export happens, at 60.5M parameters.
    ("j_ffn_s640", "joint", "ffn_und", 32, 640, None),
    ("u_all_s480", "und", "both", 32, 480, None),
    ("u_all_s1600", "und", "both", 32, 1600, None),
    ("u_r12_s1600", "und", "both", 12, 1600, None),
    ("u_ffn_s480", "und", "ffn_und", 32, 480, None),
    ("u_ffn_s1600", "und", "ffn_und", 32, 1600, None),
    ("u_ffn_s3200", "und", "ffn_und", 32, 3200, None),
    ("g_ffn_s480", "gen", "ffn_und", 32, 480, None),
    ("g_ffn_s960", "gen", "ffn_und", 32, 960, None),
    # full recipe: write into the shared MLP, then a short generation pass on placement `mlp`
    # (shared + private MLP) that calibrates the renderer. Warm-starting `mlp` from an `ffn_und`
    # adapter is a strict-False load whose only missing keys are the private-MLP tensors, which is
    # exactly the state a renderer-calibration phase should start from.
    ("ours_u480_p160", "gen", "mlp", 32, 160, "u_ffn_s480"),
    ("ours_u1600_p160", "gen", "mlp", 32, 160, "u_ffn_s1600"),
    ("ours_u1600_p320", "gen", "mlp", 32, 320, "u_ffn_s1600"),
]
# conditions that additionally get generator-preservation and recontextualisation evals (expensive)
RECIPE_DEEP = ["g_all_s960", "j_all_s640", "u_ffn_s1600", "ours_u1600_p160"]


def stage_recipe(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = {d: f"{runs}/{g}_{d}/build_meta.json" for d in ("gen", "und")}
    for d in ("gen", "und"):
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                        bm[d], needs_gpu=False))

    for tag, d, place, rank, steps, init in RECIPE_RUNS:
        ck = f"{ckpt}/r_{g}_{tag}"
        extra = ["--max_steps", str(steps), "--rank", str(rank), "--alpha", str(2 * rank)]
        deps = [f"build_{g}_{d}"] if d != "joint" else [f"build_{g}_gen", f"build_{g}_und"]
        if init:
            extra += ["--init_lora", f"{ckpt}/r_{g}_{init}"]
            deps = deps + [f"train_r_{init}"]
        jobs.append(Job(f"train_r_{tag}",
                        c_train(d, bm["gen"] if d in ("gen", "joint") else bm["und"],
                                place, ck, extra=extra,
                                build_meta_und=bm["und"] if d == "joint" else None),
                        f"{ck}/lora_state.pt", deps=deps))
        # both sides for every condition: the method's whole point is that ONE adapter has to serve
        # generation and understanding, so a condition that wins on one side and is not measured on
        # the other has not been evaluated.
        for side in ("gen", "und"):
            out = f"{res}/r_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_r_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_r_{tag}"]))

    ref_cache = f"{res}/preserve_base_feats.npz"
    base_pres = f"{res}/preserve_base.json"
    jobs.append(Job("preserve_base", c_preserve(base_pres, ref_cache, save_ref=True), base_pres))
    jobs.append(Job("recontext_base", c_recontext(names, f"{res}/recontext_base.json"),
                    f"{res}/recontext_base.json"))
    for tag in RECIPE_DEEP:
        ck = f"{ckpt}/r_{g}_{tag}"
        out_p, out_r = f"{res}/preserve_{tag}.json", f"{res}/recontext_{tag}.json"
        jobs.append(Job(f"preserve_{tag}", c_preserve(out_p, ref_cache, lora_dir=ck), out_p,
                        deps=[f"train_r_{tag}", "preserve_base"]))
        jobs.append(Job(f"recontext_{tag}", c_recontext(names, out_r, lora_dir=ck), out_r,
                        deps=[f"train_r_{tag}"]))
    return jobs


# ---- Semantic Anchoring: the ablations that decide whether the effect is what we say it is -------
# (tag, direction, placement, steps, anchor_weight, task_weight, anchor_every, layer)
# The pilot already answered the headline question and the answer was NO: SA drives semantic-address
# retrieval to a perfect 1.000 (held-out images, held-out template) and changes cross-task accuracy by
# 0.000 in the G->U direction and by -0.031 (noise) in U->G. So these runs are not looking for a
# better hyper-parameter; they exist to make the negative result impossible to dismiss:
#   *_anconly  task loss OFF. Shows the probe can be saturated with no injection learning at all, so
#              a perfect SAR certifies nothing about whether the model knows the concept.
#   w30        3x the anchor weight -- rules out "the term was too weak to matter".
#   L14        anchor at a mid-stack layer instead of the final norm -- rules out "you aligned the
#              wrong site", which is the one substantive objection to the pilot's design.
ANCHOR_RUNS = [
    ("gen_anconly_s480", "gen", "both", 480, 1.0, 0.0, 1, -1),
    ("und_anconly_s480", "und", "both", 480, 1.0, 0.0, 1, -1),
    ("gen_anc_w30_s480", "gen", "both", 480, 3.0, 1.0, 1, -1),
    ("gen_anc_L14_s480", "gen", "both", 480, 1.0, 1.0, 1, 14),
]


def stage_anchor(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = {d: f"{runs}/{g}_{d}/build_meta.json" for d in ("gen", "und")}
    for d in ("gen", "und"):
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                        bm[d], needs_gpu=False))
    for tag, d, place, steps, aw, tw, every, layer in ANCHOR_RUNS:
        ck = f"{ckpt}/a_{tag}"
        extra = ["--max_steps", str(steps), "--anchor_weight", str(aw),
                 "--task_weight", str(tw), "--anchor_every", str(every),
                 "--anchor_layer", str(layer),
                 # reference images always come from the und build, whichever side is training
                 "--anchor_images", f"{runs}/{g}_und/images"]
        jobs.append(Job(f"train_a_{tag}", c_train(d, bm[d], place, ck, extra=extra),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
        for side in ("und", "gen"):
            out = f"{res}/a_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_a_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_a_{tag}"]))
    return jobs


# ---- how big is a difference that means nothing? --------------------------------------------------
# Two runs of a nominally IDENTICAL configuration (G-inject, placement `both`, 480 steps) landed at
# 0.758 and 0.469 generation identity. The cause is that nothing seeded Python's `random` or numpy,
# which BAGEL's packing pipeline draws from, and flash-attention's backward is nondeterministic
# regardless. That is now fixed for the data stream, but it exposed a problem the paper had been
# ignoring: every concept-level bootstrap CI in this work measures variation across CONCEPTS and says
# nothing about variation across TRAINING RUNS. A comparison of two single runs can therefore look
# decisive and be noise.
#
# These runs measure the missing quantity directly: four seeds per direction, same configuration,
# both sides evaluated. The resulting spread is the yardstick every single-run contrast in the paper
# has to be read against, and we would rather publish it than have a reviewer derive it.
VARIANCE_SEEDS = [42, 43, 44, 45]

# ---- depth sweep for the anchor -------------------------------------------------------------------
# Anchoring at the FINAL norm is inert (§4.13). Anchoring the same objective at layer 14 of 28, in a
# single run, gave direct 1.000 and cross 0.850 against a 0.758 / 0.600 baseline -- and the lowest
# training MSE we have recorded (0.150). Either mid-stack anchoring genuinely changes the computation
# while readout-level anchoring only relabels its output, or that run was lucky. §4.14 says a single
# run cannot tell us which.
#
# So: three seeds at layer 14, plus one run each at layers 7 and 21 to see whether the effect is a
# smooth function of depth or a property of one site. The no-anchor baseline for this comparison is
# the variance stage itself -- four seeds of the identical configuration without the term -- which is
# the matched control this needs and the reason that stage runs first.
# The final-layer arm is repeated here at the same three seeds. The original pilot predates the
# seeding fix, so comparing it against these post-fix runs would confound the intervention with the
# code change; every cell of the depth comparison has to come from the same code and the same seeds,
# with the variance stage's no-anchor runs (identical seeds, identical config) as the baseline.
ANCHOR_DEPTH = ([("L14", 14, s) for s in (42, 43, 44)]
                + [("Lfinal", -1, s) for s in (42, 43, 44)]
                + [("L7", 7, 42), ("L21", 21, 42), ("L3", 3, 42), ("L24", 24, 42)])

# The objection mid-stack anchoring has to answer: the anchor embeds images through the und pathway,
# so has it simply become understanding-side training in disguise? The answer is a task-off run AT
# THE SAME DEPTH -- anchor on, injection loss off. If the anchor alone teaches naming, the gain is
# not transfer; if it lands at the floor, the anchor only makes the GENERATION objective's learning
# exportable, which is the claim. (The final-layer task-off control already lands at the floor, but
# that is the depth where the anchor does nothing anyway, so it settles nothing about layer 14.)
# The U-side runs test whether the depth effect is direction-specific.
ANCHOR_DEPTH_CTRL = [("gen_anconly_L14", "gen", 14, 0.0, 42),
                     ("gen_anconly_L14b", "gen", 14, 0.0, 43),
                     ("und_anc_L14", "und", 14, 1.0, 42),
                     ("und_anc_L14b", "und", 14, 1.0, 43)]


def stage_anchor_depth(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = f"{runs}/{g}_gen/build_meta.json"
    jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                    needs_gpu=False))
    for lbl, layer, seed in ANCHOR_DEPTH:
        tag = f"gen_anc_{lbl}_seed{seed}"
        ck = f"{ckpt}/a_{tag}"
        jobs.append(Job(f"train_a_{tag}",
                        c_train("gen", bm, "both", ck,
                                extra=["--max_steps", "480", "--seed", str(seed),
                                       "--anchor_weight", "1.0", "--anchor_layer", str(layer),
                                       "--anchor_images", f"{runs}/{g}_und/images"]),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_gen"]))
        for side in ("und", "gen"):
            out = f"{res}/a_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_a_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_a_{tag}"]))

    bm_und = f"{runs}/{g}_und/build_meta.json"
    jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"), bm_und,
                    needs_gpu=False))
    for tag, d, layer, tw, seed in ANCHOR_DEPTH_CTRL:
        ck = f"{ckpt}/a_{tag}"
        jobs.append(Job(f"train_a_{tag}",
                        c_train(d, bm if d == "gen" else bm_und, "both", ck,
                                extra=["--max_steps", "480", "--seed", str(seed),
                                       "--anchor_weight", "1.0", "--anchor_layer", str(layer),
                                       "--task_weight", str(tw),
                                       "--anchor_images", f"{runs}/{g}_und/images"]),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
        for side in ("und", "gen"):
            out = f"{res}/a_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_a_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_a_{tag}"]))
    return jobs


# ---- the entry-point sweep -------------------------------------------------------------------
# The deflationary reading of the anchor result: SA pulls the name's mid-stack state onto the
# model's own encoding of the training images, and the pretrained generation pathway already knows
# how to decode such a state -- so SA is textual inversion moved off the embedding layer, no weight
# update needed. If that is right, the paper is about WHERE conditioning must enter the
# computation, and C4's embedding-layer failure is one endpoint of that curve rather than a
# separate control. If it is wrong, the claim that shared computation must be CHANGED survives.
#
# This settles it with the cheapest possible intervention. Every model weight is frozen; the only
# trainable tensor is one vector per concept -- the same 8 x 3584 at every depth -- added to the
# residual stream at one site. The objective is SA's InfoNCE read at the SAME site, so the address
# probe is driven to ceiling at EVERY depth by construction. The probe is pinned; only capability
# is allowed to move. (At the embedding endpoint the probe cannot be read at its own site, so it is
# read at layer 0's output, which the embedding almost directly determines.)
# Layer 0's output stands in for the embedding endpoint: it is one block downstream, and unlike a
# true embedding edit it is solvable in closed form at its own site, which is what keeps the probe
# pinned across the sweep. The genuine embedding-layer condition is C4 (§4.6), trained on the task
# loss, and the learned arm below re-runs it under this objective.
ENTRY_LAYERS = [0, 3, 7, 10, 14, 17, 21, 24, 25, 26, 27, -1]
# a learned control at the two decisive depths: does an optimiser find something the closed-form
# patch misses, and does the embedding endpoint behave like layer 0 when it is fit rather than set?
ENTRY_LEARNED = [(14, 14), (-1, -1), (-2, 0)]


def _entry_tag(layer):
    return "ti_" + {-2: "embed", -1: "final"}.get(layer, f"L{layer}")


def stage_entry(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = f"{runs}/{g}_gen/build_meta.json"
    imgs = f"{runs}/{g}_und/images"
    jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                    needs_gpu=False))
    jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"),
                    f"{runs}/{g}_und/build_meta.json", needs_gpu=False))

    def add(tag, extra):
        ck = f"{ckpt}/{tag}"
        jobs.append(Job(f"train_{tag}",
                        c_train("gen", bm, "both", ck, train_mode="hidden", extra=extra),
                        f"{ck}/hidden_state.pt", deps=[f"build_{g}_gen", f"build_{g}_und"]))
        for side in ("und", "gen"):
            out = f"{res}/{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_{tag}"]))

    for layer in ENTRY_LAYERS:
        add(_entry_tag(layer),
            ["--max_steps", "-1", "--hidden_init", "address", "--hidden_layer", str(layer),
             "--anchor_weight", "1.0", "--task_weight", "0.0", "--anchor_layer", str(layer),
             "--anchor_images", imgs])
    for layer, read in ENTRY_LEARNED:
        add(_entry_tag(layer) + "_learned",
            ["--max_steps", "480", "--seed", "42", "--lr", "2.0",
             "--hidden_layer", str(layer), "--anchor_weight", "1.0", "--task_weight", "0.0",
             "--anchor_layer", str(read), "--anchor_images", imgs])
    return jobs


# ---- where exactly does the cliff fall? ------------------------------------------------------
# The depth profile is a plateau from layer 3 to 24 and a collapse at the final norm. Three layers
# separate the last working site from the dead one, so "mid-stack works, readout does not" is a
# description, not a mechanism. Layers 25-27 say whether the collapse is gradual over the last
# blocks or lands on one operator; the last layer's output, hooked BEFORE self.norm, is the same
# site as the final-norm arm minus exactly one RMSNorm. If 27-pre works and post-norm does not,
# the failure has an address.
CLIFF_RUNS = ([(l, s) for l in (25, 26, 27) for s in (42, 43)]
              + [(l, 43) for l in (3, 7, 21, 24)])       # 2nd seed for the plateau interior


def stage_cliff(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = f"{runs}/{g}_gen/build_meta.json"
    jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                    needs_gpu=False))
    jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"),
                    f"{runs}/{g}_und/build_meta.json", needs_gpu=False))
    for layer, seed in CLIFF_RUNS:
        tag = f"gen_anc_L{layer}_seed{seed}"
        ck = f"{ckpt}/a_{tag}"
        jobs.append(Job(f"train_a_{tag}",
                        c_train("gen", bm, "both", ck,
                                extra=["--max_steps", "480", "--seed", str(seed),
                                       "--anchor_weight", "1.0", "--anchor_layer", str(layer),
                                       "--anchor_images", f"{runs}/{g}_und/images"]),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_gen", f"build_{g}_und"]))
        for side in ("und", "gen"):
            out = f"{res}/a_{tag}_eval_{side}.json"
            jobs.append(Job(f"eval_a_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                            out, deps=[f"train_a_{tag}"]))
    return jobs


def stage_variance(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    for d in ("gen", "und"):
        bm = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"), bm,
                        needs_gpu=False))
        for s in VARIANCE_SEEDS:
            tag = f"{d}_s480_seed{s}"
            ck = f"{ckpt}/v_{g}_{tag}"
            jobs.append(Job(f"train_v_{tag}",
                            c_train(d, bm, "both", ck,
                                    extra=["--max_steps", "480", "--seed", str(s)]),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_{d}"]))
            for side in ("und", "gen"):
                out = f"{res}/v_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_v_{tag}_{side}", c_eval(names, side, out, lora_dir=ck),
                                out, deps=[f"train_v_{tag}"]))
    return jobs


# ---- the scale-up ----------------------------------------------------------------------------
# Every remaining soft number in this paper traces to the same cause: identity is measured over 8
# concepts, and two runs of an identical configuration have landed 0.29 apart. That is the one
# source of uncertainty compute can actually buy down, so this stage spends it there rather than on
# longer training -- more steps would only push every condition towards its own ceiling and blunt
# the contrasts the paper is built on.
#
# Design. Concept count per run stays at EIGHT. Growing K would change the task (more concepts to
# keep apart, a harder retrieval) and make nothing comparable to what is already measured. Instead
# there are SEVEN disjoint groups of eight, so each condition is a 56-concept measurement AND a
# 7-run measurement: the concept-level bootstrap and the run-level spread come out of the same
# sweep, which is exactly the pair §4.14 showed the paper was missing.
#
# The retrieval bank stays 24-wide for every group -- the group's own 8 plus the 16 from the next
# two groups, cyclically. For g0/g1/g2 that is the identical 24-name bank every earlier table used,
# so the scaled numbers sit on the same axis as the originals instead of on a harder one.
SCALE_GROUPS = [f"g{i}" for i in range(7)]


def bank_for(g):
    i = int(g[1:])
    return GROUPS[g] + GROUPS[f"g{(i + 1) % 7}"] + GROUPS[f"g{(i + 2) % 7}"]


# (tag, direction, placement, steps, extra) -- the conditions whose numbers the paper argues from
SCALE_CONDS = [
    ("gen_both",  "gen", "both",     480, []),          # RQ1 direct/cross, generation side
    ("und_both",  "und", "both",     480, []),          # RQ1 direct/cross, understanding side
    ("und_attn",  "und", "attn_und", 480, []),          # §4.4.1 carrier: attention only
    ("und_ffn",   "und", "ffn_und",  480, []),          # §4.4.1 carrier: MLP only
    ("gen_mlp",   "gen", "mlp",      480, []),          # the recipe's generation-side placement
    ("anc_L14",   "gen", "both",     480, ["--anchor_weight", "1.0", "--anchor_layer", "14"]),
    ("anconly_L14", "gen", "both",   480, ["--anchor_weight", "1.0", "--anchor_layer", "14",
                                           "--task_weight", "0.0"]),
    ("anconly_fin", "gen", "both",   480, ["--anchor_weight", "1.0", "--anchor_layer", "-1",
                                           "--task_weight", "0.0"]),
]


def stage_scale(runs, ckpt, res):
    jobs = []
    for g in SCALE_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = {}
        for d in ("gen", "und"):
            bm[d] = f"{runs}/{g}_{d}/build_meta.json"
            jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                            bm[d], needs_gpu=False))
        for tag, d, place, steps, extra in SCALE_CONDS:
            ck = f"{ckpt}/s_{g}_{tag}"
            ex = ["--max_steps", str(steps), "--seed", "42"] + list(extra)
            if any(a == "--anchor_weight" for a in extra):
                ex += ["--anchor_images", f"{runs}/{g}_und/images"]
            jobs.append(Job(f"train_s_{g}_{tag}", c_train(d, bm[d], place, ck, extra=ex),
                            f"{ck}/lora_state.pt",
                            deps=[f"build_{g}_gen", f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/s_{g}_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_s_{g}_{tag}_{side}",
                                c_eval(names, side, out, lora_dir=ck, bank=bank),
                                out, deps=[f"train_s_{g}_{tag}"]))
        # the untouched model, per group, so every delta has a matched floor at this scale
        for side in ("und", "gen"):
            out = f"{res}/s_{g}_base_eval_{side}.json"
            jobs.append(Job(f"eval_s_{g}_base_{side}", c_eval(names, side, out, bank=bank), out))
    return jobs


# ---- is any of this about a new VISUAL ENTITY, or only about a new NAME for a known category? --
#
# The concepts are single Objaverse assets, each drawn from a distinct category (one elephant, one
# violin, one teapot). A 24-way DINOv2 retrieval over such a bank can be won by drawing a generic
# member of the right category, so on that bank "identity" does not distinguish learning the asset
# from attaching the pseudo-name to "elephant". Every identity number in the paper inherits the
# ambiguity, and it is the single most damaging thing a reviewer can say about the setup.
#
# The pool already contains the fix. 24 of the 31 Objaverse categories were fetched with three
# assets and two were rendered, so 24 same-category SIBLING PAIRS exist. A group built out of four
# such pairs makes the category uninformative by construction:
#
#   * the 24-wide retrieval bank (own 8 + the other two fine-grained groups) now contains, for
#     every concept, another asset of the same category -- so top-1 requires the instance;
#   * `pair2_acc` compares the target against its sibling alone: same category, chance 0.5, no
#     category shortcut available at all;
#   * 4-way naming draws distractors from the group, so the sibling appears among the options;
#     `naming_2way_sibling` forces the choice down to the two same-category names.
#
# Difficulty is held at the paper's standard everywhere else: K = 8 concepts, a 24-wide bank,
# identical recipes and step counts, three groups for a paired bootstrap.
FG_PAIRS = [("brindolt", "norquil"),   ("glimshaw", "grommil"),    # elephant, violin
            ("quenzel", "zabbin"),     ("fribbeck", "traffle"),    # teapot, backpack
            ("delmorak", "zhukkel"),   ("nabbeth", "xanthril"),    # owl, guitar
            ("wuzzle", "yubbin"),      ("clabbin", "thoblin"),     # mug, bicycle
            ("crendal", "yolquin"),    ("narvle", "yendral"),      # turtle, banjo
            ("lumbrix", "plindor"),    ("lorvish", "wexanth")]     # barrel, umbrella
FG_GROUPS = {f"fg{i}": [n for p in FG_PAIRS[i * 4:(i + 1) * 4] for n in p] for i in range(3)}
SIBLING = {a: b for p in FG_PAIRS for a, b in (p, p[::-1])}

# the conditions the paper argues from, one per position on the entry-point axis
FG_CONDS = [
    ("gen_both",    "gen", "both", 480, []),                       # G-inject, the headline
    ("und_both",    "und", "both", 480, []),                       # U-inject
    ("anc_L14",     "gen", "both", 480, ["--anchor_weight", "1.0", "--anchor_layer", "14"]),
    ("anconly_L14", "gen", "both", 480, ["--anchor_weight", "1.0", "--anchor_layer", "14",
                                         "--task_weight", "0.0"]),
]


def fg_bank(g):
    i = int(g[2:])
    return FG_GROUPS[g] + FG_GROUPS[f"fg{(i + 1) % 3}"] + FG_GROUPS[f"fg{(i + 2) % 3}"]


def _one_per_category():
    """One concept per Objaverse category, so a bank drawn from this pool never contains two assets
    of the same kind. This is the matched control the fine-grained bank is compared against: same
    width, same encoder, same generated images, no same-category distractor."""
    seen, pool = set(), []
    for n in ALL_NAMES:
        meta = os.path.join(CONCEPTS, n, "meta.json")
        if not os.path.exists(meta):
            continue
        cat = json.load(open(meta))["glb"].split("/objaverse_glb/")[1].split("/")[0]
        if cat not in seen:
            seen.add(cat)
            pool.append(n)
    return pool


COARSE_POOL = _one_per_category()


def c_eval_fg(names, side, out, lora_dir=None, bank=None, n_gen=16):
    cmd = c_eval(names, side, out, lora_dir=lora_dir, n_gen=n_gen, bank=bank)
    cmd += ["--siblings", *[f"{n}:{SIBLING[n]}" for n in names],
            "--clip_path", os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14")]
    if side == "gen":
        cmd += ["--coarse_bank", *COARSE_POOL]
    return cmd


def stage_finegrained(runs, ckpt, res):
    jobs = []
    for g, names in FG_GROUPS.items():
        bank = fg_bank(g)
        bm = {}
        for d in ("gen", "und"):
            bm[d] = f"{runs}/{g}_{d}/build_meta.json"
            jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"),
                            bm[d], needs_gpu=False))
        for tag, d, place, steps, extra in FG_CONDS:
            ck = f"{ckpt}/fg_{g}_{tag}"
            ex = ["--max_steps", str(steps), "--seed", "42"] + list(extra)
            if any(a == "--anchor_weight" for a in extra):
                ex += ["--anchor_images", f"{runs}/{g}_und/images"]
            jobs.append(Job(f"train_fg_{g}_{tag}", c_train(d, bm[d], place, ck, extra=ex),
                            f"{ck}/lora_state.pt",
                            deps=[f"build_{g}_gen", f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/fg_{g}_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_fg_{g}_{tag}_{side}",
                                c_eval_fg(names, side, out, lora_dir=ck, bank=bank),
                                out, deps=[f"train_fg_{g}_{tag}"]))
        # the closed-form activation patch: no gradient step, so it is a train job only nominally
        ckp = f"{ckpt}/fg_{g}_ti_L7"
        jobs.append(Job(f"train_fg_{g}_ti_L7",
                        c_train("gen", bm["gen"], "both", ckp, train_mode="hidden",
                                extra=["--max_steps", "-1", "--hidden_init", "address",
                                       "--hidden_layer", "7", "--anchor_weight", "1.0",
                                       "--task_weight", "0.0", "--anchor_layer", "7",
                                       "--anchor_images", f"{runs}/{g}_und/images"]),
                        f"{ckp}/hidden_state.pt",
                        deps=[f"build_{g}_gen", f"build_{g}_und"]))
        for side in ("und", "gen"):
            out = f"{res}/fg_{g}_ti_L7_eval_{side}.json"
            jobs.append(Job(f"eval_fg_{g}_ti_L7_{side}",
                            c_eval_fg(names, side, out, lora_dir=ckp, bank=bank),
                            out, deps=[f"train_fg_{g}_ti_L7"]))
        for side in ("und", "gen"):
            out = f"{res}/fg_{g}_base_eval_{side}.json"
            jobs.append(Job(f"eval_fg_{g}_base_{side}",
                            c_eval_fg(names, side, out, bank=bank), out))
    return jobs


# ---- is the variable DEPTH, or the COMPUTATION that runs after the entry point? ----------------
#
# The entry-point sweep moves the site and reads depth off the layer index, so depth and
# downstream computation move together and the thesis' own independent variable is never
# manipulated on its own. Here the site is FIXED at layer 7 (the best activation-patch depth) and
# computation is removed instead, by making k consecutive blocks pass their stream through:
#
#   post-k : the k blocks right after the site -- computation the injected state must pass through
#   pre-k  : the k blocks right before it      -- the same k blocks of damage, upstream of the edit
#
# Both arms remove exactly k blocks from a 28-block stack, so "the model got worse" is matched by
# construction; the preservation run measures how much general drawing ability each window costs,
# which is what the two arms are compared at. The thesis predicts the concept dies in the post arm
# and survives the pre arm at equal general damage. It is falsifiable: if identity tracks the
# damage rather than the window, layer count is all we ever had.
DC_SITE = 7
DC_KS = [2, 4, 6]


def stage_downstream(runs, ckpt, res):
    jobs = []
    g, names = "g0", GROUPS["g0"]
    bm = f"{runs}/{g}_gen/build_meta.json"
    imgs = f"{runs}/{g}_und/images"
    jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                    needs_gpu=False))
    jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"),
                    f"{runs}/{g}_und/build_meta.json", needs_gpu=False))
    def add(tag, blocks):
        # One patch PER ARM, solved on the ablated model. A patch solved on the intact network is
        # the wrong patch for a network missing four of its blocks, and using it would make the
        # pre-window arm fail because its edit no longer matches the state it edits -- which is not
        # the hypothesis under test. Solving under the ablation costs only forward passes.
        ck = f"{ckpt}/dc_patch_{tag}"
        ex = ["--max_steps", "-1", "--hidden_init", "address",
              "--hidden_layer", str(DC_SITE), "--anchor_weight", "1.0",
              "--task_weight", "0.0", "--anchor_layer", str(DC_SITE), "--anchor_images", imgs]
        if blocks:
            ex += ["--ablate_blocks", *[str(b) for b in blocks]]
        jobs.append(Job(f"train_dc_{tag}", c_train("gen", bm, "both", ck, train_mode="hidden",
                                                   extra=ex),
                        f"{ck}/hidden_state.pt", deps=[f"build_{g}_gen", f"build_{g}_und"]))
        out = f"{res}/dc_{tag}_eval_gen.json"
        cmd = c_eval(names, "gen", out, lora_dir=ck)
        if blocks:
            cmd += ["--ablate_blocks", *[str(b) for b in blocks]]
        jobs.append(Job(f"eval_dc_{tag}", cmd, out, deps=[f"train_dc_{tag}"]))
        # matched general-damage control: same ablation, no concept, ordinary prompts
        pout = f"{res}/dc_{tag}_preserve.json"
        pcmd = c_preserve(pout, f"{res}/dc_base_feats.npz", save_ref=(tag == "k0"))
        if blocks:
            pcmd += ["--ablate_blocks", *[str(b) for b in blocks]]
        jobs.append(Job(f"preserve_dc_{tag}", pcmd, pout,
                        deps=[] if tag == "k0" else ["preserve_dc_k0"]))

    from src.eval.block_ablate import window
    add("k0", [])
    for k in DC_KS:
        for where in ("post", "pre"):
            add(f"{where}{k}", window(DC_SITE, k, where, 28))
    return jobs


# ---- the like-for-like weight curve --------------------------------------------------------
#
# The entry-point figure puts two curves on one axis and says they differ only in WHAT MAY CHANGE.
# That was not true as first measured: the activation arm is anchor-only (with every weight frozen
# there is no task loss to compute), while the weight arm came from the anchor-depth sweep, which
# trains anchor + flow matching. A reader comparing the curves would be reading the task loss as
# part of the difference between activations and weights.
#
# This stage supplies the missing arm: the SAME anchor objective, task loss off, as a rank-32
# adapter, at every depth the activation sweep visits. Only then does "same objective, same site,
# only the medium differs" describe the figure. Layers 14 and the final norm already exist from the
# scale stage and are not repeated.
ANCHOR_ONLY_DEPTH = [3, 7, 10, 21, 24, 26, 27]


def stage_anchor_only(runs, ckpt, res):
    """The weight curve, on all seven groups.

    Measured first on g0 alone, which is enough for a paired contrast against the final norm but
    not for the layer-by-layer curve the entry-point figure actually plots: identity has a group
    spread of +/-0.10-0.17 even at eight concepts, so a single group cannot say whether the decline
    from layer 14 to 27 is graded or a step. Groups are run with bank_for(g) exactly as the scale
    stage does, so every site sits at identical task difficulty across groups and the curve can be
    bootstrapped over groups rather than over concepts within one.

    g0 is re-run rather than reusing its checkpoints: training is identical, but the eval bank must
    come from the same bank_for() rule as the other six or the curves are not on one scale."""
    jobs = []
    for g in SCALE_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = f"{runs}/{g}_gen/build_meta.json"
        imgs = f"{runs}/{g}_und/images"
        jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                        needs_gpu=False))
        jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"),
                        f"{runs}/{g}_und/build_meta.json", needs_gpu=False))
        for layer in ANCHOR_ONLY_DEPTH:
            tag = f"anconly_L{layer}"
            ck = f"{ckpt}/ao_{g}_{tag}"
            jobs.append(Job(f"train_ao_{g}_{tag}",
                            c_train("gen", bm, "both", ck,
                                    extra=["--max_steps", "480", "--seed", "42",
                                           "--anchor_weight", "1.0", "--anchor_layer", str(layer),
                                           "--task_weight", "0.0", "--anchor_images", imgs]),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_gen", f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/ao_{g}_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_ao_{g}_{tag}_{side}",
                                c_eval(names, side, out, lora_dir=ck, bank=bank),
                                out, deps=[f"train_ao_{g}_{tag}"]))
    return jobs


def stage_entry7g(runs, ckpt, res):
    """The ACTIVATION curve, on all seven groups, scored under two encoders.

    Two gaps close here at once, and they close together because both are answered by the same
    generations.

    (1) Scale. `stage_anchor_only` re-measured the WEIGHT arm on seven groups and the shape moved a
    long way -- the g0 reading of a flat plateau from layer 3 became a rise to a mid-stack peak, and
    one paired contrast that had looked real became a null. The activation arm was still one group,
    so the figure was plotting two curves at different sample sizes and only one of them had been
    stress-tested. Same groups, same bank_for() rule, so the two arms are finally on one scale and
    the activation curve can be bootstrapped over groups.

    (2) Encoder. Identity is a 24-way retrieval hit rate under DINOv2. That is a similarity
    structure, not a ground truth, and the depth window is the paper's central claim -- if the
    window is partly an artefact of one encoder's notion of sameness, the claim is weaker than it
    reads. Passing --clip_path scores the SAME images under CLIP's vision tower in the same pass,
    so the two columns differ in nothing but the encoder. The fine-grained section already did this
    for six conditions; doing it across depth is what tests the curve rather than the endpoints.

    The closed-form patch needs no gradient step (`--max_steps -1`), so the whole sweep costs
    generation and scoring only."""
    jobs = []
    for g in SCALE_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = f"{runs}/{g}_gen/build_meta.json"
        imgs = f"{runs}/{g}_und/images"
        jobs.append(Job(f"build_{g}_gen", c_build(names, "gen", f"{runs}/{g}_gen"), bm,
                        needs_gpu=False))
        jobs.append(Job(f"build_{g}_und", c_build(names, "und", f"{runs}/{g}_und"),
                        f"{runs}/{g}_und/build_meta.json", needs_gpu=False))
        for layer in ENTRY_LAYERS:
            tag = f"e7_{g}_{_entry_tag(layer)}"
            ck = f"{ckpt}/{tag}"
            jobs.append(Job(f"train_{tag}",
                            c_train("gen", bm, "both", ck, train_mode="hidden",
                                    extra=["--max_steps", "-1", "--hidden_init", "address",
                                           "--hidden_layer", str(layer), "--anchor_weight", "1.0",
                                           "--task_weight", "0.0", "--anchor_layer", str(layer),
                                           "--anchor_images", imgs]),
                            f"{ck}/hidden_state.pt",
                            deps=[f"build_{g}_gen", f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_{tag}_{side}",
                                c_eval(names, side, out, lora_dir=ck, bank=bank,
                                       clip=(side == "gen")),
                                out, deps=[f"train_{tag}"]))
    return jobs


# ---- rebuttal stages (TMLR review, Sept 2026) --------------------------------------------------
# Every stage below reuses the scale-stage recipe verbatim (480 steps, seed 42, bank_for(g)) so the
# new rows sit on the same axis as Table 1 / Table 4. Results go to results/rebuttal/.
REB_GROUPS = [f"g{i}" for i in range(7)]      # narrowed with --groups


def c_ctxfree(names, out, lora_dir=None):
    cmd = [PY, "-m", "src.eval.eval_ctxfree_naming", "--names", *names, "--out", out, "--gpu", "0"]
    if lora_dir:
        cmd += ["--lora_dir", lora_dir]
    return cmd


def c_geneval(out, lora_dir=None, n_gen=2):
    cmd = [PY, "-m", "src.eval.eval_geneval", "--out", out, "--gpu", "0", "--n_gen", str(n_gen)]
    if lora_dir:
        cmd += ["--lora_dir", lora_dir]
    return cmd


def _reb_build(jobs, runs, g):
    names = GROUPS[g]
    bm = {}
    for d in ("gen", "und"):
        bm[d] = f"{runs}/{g}_{d}/build_meta.json"
        jobs.append(Job(f"build_{g}_{d}", c_build(names, d, f"{runs}/{g}_{d}"), bm[d],
                        needs_gpu=False))
    return bm


# E5. Parameter-matched carrier comparison. Qwen2.5-7B LoRA cost per unit rank: attention
# 22,528 (q,k,v,o), MLP 67,584 (gate,up,down) -> MLP r32 (60.5M) is 3x attention r32 (20.2M).
# attn r96 == ffn r32 in parameters; ffn r11 ~= attn r32.
CARRIER_PM = [("und_attn_r96", "attn_und", 96), ("und_ffn_r11", "ffn_und", 11)]
CARRIER_OLD = [("und_attn", "attn_und", 32), ("und_ffn", "ffn_und", 32)]     # s_{g}_* checkpoints


def stage_carrier_pm(runs, ckpt, res):
    jobs = []
    for g in REB_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = _reb_build(jobs, runs, g)
        for tag, place, rank in CARRIER_PM:
            ck = f"{ckpt}/pm_{g}_{tag}"
            ex = ["--max_steps", "480", "--seed", "42", "--rank", str(rank), "--alpha", str(2 * rank)]
            jobs.append(Job(f"train_pm_{g}_{tag}", c_train("und", bm["und"], place, ck, extra=ex),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/pm_{g}_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_pm_{g}_{tag}_{side}",
                                c_eval(names, side, out, lora_dir=ck, bank=bank), out,
                                deps=[f"train_pm_{g}_{tag}"]))
            out = f"{res}/pm_{g}_{tag}_ctxfree.json"
            jobs.append(Job(f"ctxfree_pm_{g}_{tag}", c_ctxfree(names, out, ck), out,
                            deps=[f"train_pm_{g}_{tag}"]))
        # context-free production for the two existing r32 arms, same probe, same names
        for tag, place, rank in CARRIER_OLD:
            out = f"{res}/pm_{g}_{tag}_ctxfree.json"
            jobs.append(Job(f"ctxfree_pm_{g}_{tag}", c_ctxfree(names, out, f"{ckpt}/s_{g}_{tag}"), out))
    return jobs


# E1. Decouple the trainable prefix from the depth at which the anchor is read.
# All runs: anchor-only (task_weight 0), gen direction, placement `both` restricted to a block range.
# (tag, lora_layers, anchor_layer)
DECOUPLE = (
    # A. readout fixed at 14, trainable prefix shrinks (0-14 is s_{g}_anconly_L14)
    [(f"A_{a}-14_r14", f"{a}-14", 14) for a in (7, 10, 14)]
    # B. trainable blocks fixed at 0-10, readout moves deeper (frozen blocks between)
    + [(f"B_0-10_r{L}", "0-10", L) for L in (14, 21, 27, -1)]
    # C. fixed-width windows ending at the readout: width 4 and width 1
    + [(f"C4_r{L}", f"{max(0, L - 3)}-{L}", L) for L in (3, 7, 10, 14, 21, 26)]
    + [(f"C1_r{L}", f"{L}-{L}", L) for L in (3, 7, 10, 14, 21, 26)]
)


def stage_decouple(runs, ckpt, res):
    jobs = []
    for g in REB_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = _reb_build(jobs, runs, g)
        imgs = f"{runs}/{g}_und/images"
        for tag, lyr, al in DECOUPLE:
            ck = f"{ckpt}/dc_{g}_{tag}"
            ex = ["--max_steps", "480", "--seed", "42", "--anchor_weight", "1.0",
                  "--anchor_layer", str(al), "--task_weight", "0.0", "--anchor_images", imgs,
                  "--lora_layers", lyr]
            jobs.append(Job(f"train_dc_{g}_{tag}", c_train("gen", bm["gen"], "both", ck, extra=ex),
                            f"{ck}/lora_state.pt", deps=[f"build_{g}_gen", f"build_{g}_und"]))
            for side in ("und", "gen"):
                out = f"{res}/dc_{g}_{tag}_eval_{side}.json"
                jobs.append(Job(f"eval_dc_{g}_{tag}_{side}",
                                c_eval(names, side, out, lora_dir=ck, bank=bank,
                                       clip=(side == "gen")),
                                out, deps=[f"train_dc_{g}_{tag}"]))
    return jobs


# E2. General-ability retention beyond one group, and the flow-step dose-response.
# (tag, direction, placement, steps, extra)
FORGET_CONDS = [
    ("g_all_s640", "gen", "both", 640, []),
    ("g_all_s960", "gen", "both", 960, []),
    ("j_all_s640", "joint", "both", 640, []),
    ("j_all_s960", "joint", "both", 960, []),
    ("anc_L14_s480", "gen", "both", 480, ["--anchor_weight", "1.0", "--anchor_layer", "14"]),
]


def stage_forget(runs, ckpt, res):
    jobs = []
    jobs.append(Job("geneval_base", c_geneval(f"{res}/geneval_base.json"),
                    f"{res}/geneval_base.json"))
    for g in REB_GROUPS:
        bm = _reb_build(jobs, runs, g)
        imgs = f"{runs}/{g}_und/images"
        # anchor-only already exists as s_{g}_anconly_L14 (scale stage); score it directly
        out = f"{res}/geneval_fg_{g}_anconly_L14.json"
        jobs.append(Job(f"geneval_{g}_anconly_L14",
                        c_geneval(out, f"{ckpt}/s_{g}_anconly_L14"), out))
        for tag, d, place, steps, extra in FORGET_CONDS:
            if g == "g0" and tag in ("g_all_s160", "g_all_s960", "j_all_s640", "g_all_s480"):
                pass   # g0 checkpoints exist under r_g0_*; re-trained here for one code path
            ck = f"{ckpt}/fg_{g}_{tag}"
            ex = ["--max_steps", str(steps), "--seed", "42"] + list(extra)
            if extra:
                ex += ["--anchor_images", imgs]
            deps = [f"build_{g}_gen"] + ([f"build_{g}_und"] if d == "joint" or extra else [])
            jobs.append(Job(f"train_fg_{g}_{tag}",
                            c_train(d, bm["gen"], place, ck, extra=ex,
                                    build_meta_und=bm["und"] if d == "joint" else None),
                            f"{ck}/lora_state.pt", deps=deps))
            out = f"{res}/geneval_fg_{g}_{tag}.json"
            jobs.append(Job(f"geneval_fg_{g}_{tag}", c_geneval(out, ck), out,
                            deps=[f"train_fg_{g}_{tag}"]))
    return jobs


# E6 (second review). Identity-vs-GenEval checkpoint curves: does the generative route's cost come
# from overtraining? One run per recipe, adapters saved along the way (LR is constant after warmup,
# so s<k> is the same run stopped at step k). Every checkpoint gets identity (both sides) and GenEval.
# (tag, direction, total steps, intermediate saves, extra)
CURVE_CONDS = [
    ("g_all", "gen", 960, [160, 320, 480, 640], []),
    ("j_all", "joint", 960, [320, 640], []),
    ("anconly_L14", "gen", 480, [160, 320], ["--anchor_weight", "1.0", "--anchor_layer", "14",
                                            "--task_weight", "0.0"]),
]


def stage_curve(runs, ckpt, res):
    jobs = []
    for g in REB_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = _reb_build(jobs, runs, g)
        imgs = f"{runs}/{g}_und/images"
        for tag, d, steps, saves, extra in CURVE_CONDS:
            ck = f"{ckpt}/cv_{g}_{tag}"
            ex = ["--max_steps", str(steps), "--seed", "42", "--save_at", *map(str, saves)]
            ex += list(extra) + (["--anchor_images", imgs] if extra else [])
            deps = [f"build_{g}_gen"] + ([f"build_{g}_und"] if d == "joint" or extra else [])
            jobs.append(Job(f"train_cv_{g}_{tag}",
                            c_train(d, bm["gen"], "both", ck, extra=ex,
                                    build_meta_und=bm["und"] if d == "joint" else None),
                            f"{ck}/lora_state.pt", deps=deps))
            for k in saves + [steps]:
                lora = ck if k == steps else f"{ck}/s{k}"
                key = f"cv_{g}_{tag}_s{k}"
                for side in ("gen", "und"):
                    out = f"{res}/{key}_eval_{side}.json"
                    jobs.append(Job(f"eval_{key}_{side}",
                                    c_eval(names, side, out, lora_dir=lora, bank=bank,
                                           clip=(side == "gen")),
                                    out, deps=[f"train_cv_{g}_{tag}"]))
                out = f"{res}/geneval_{key}.json"
                jobs.append(Job(f"geneval_{key}", c_geneval(out, lora), out,
                                deps=[f"train_cv_{g}_{tag}"]))
    return jobs


# E7 (third review). Preservation-aware generative baseline: DreamBooth prior preservation. The
# base model's own class images (gen_prior.py) are mixed 1:1 into the G-inject data under class-word
# captions; same steps, seed and checkpoint schedule as the curve stage's generation-only recipe.
PRIOR_SAVES, PRIOR_STEPS = [320, 640], 960


def stage_prior(runs, ckpt, res):
    jobs = []
    prior_root = os.path.join(REPO, "data", "prior")
    for g in REB_GROUPS:
        names, bank = GROUPS[g], bank_for(g)
        bm = _reb_build(jobs, runs, g)
        mark = os.path.join(prior_root, "_done_" + "_".join(sorted(names))[:200])
        jobs.append(Job(f"prior_imgs_{g}",
                        [PY, "-m", "src.data_build.gen_prior", "--names", *names,
                         "--out", prior_root, "--n", "60", "--gpu", "0"], mark))
        bmp = f"{runs}/{g}_gen_prior/build_meta.json"
        jobs.append(Job(f"build_{g}_gen_prior",
                        c_build(names, "gen", f"{runs}/{g}_gen_prior") + ["--prior_root", prior_root],
                        bmp, deps=[f"prior_imgs_{g}"], needs_gpu=False))
        ck = f"{ckpt}/pp_{g}_g_all"
        ex = ["--max_steps", str(PRIOR_STEPS), "--seed", "42", "--save_at", *map(str, PRIOR_SAVES)]
        jobs.append(Job(f"train_pp_{g}", c_train("gen", bmp, "both", ck, extra=ex),
                        f"{ck}/lora_state.pt", deps=[f"build_{g}_gen_prior"]))
        for k in PRIOR_SAVES + [PRIOR_STEPS]:
            lora = ck if k == PRIOR_STEPS else f"{ck}/s{k}"
            key = f"pp_{g}_g_all_s{k}"
            for side in ("gen", "und"):
                out = f"{res}/{key}_eval_{side}.json"
                jobs.append(Job(f"eval_{key}_{side}",
                                c_eval(names, side, out, lora_dir=lora, bank=bank,
                                       clip=(side == "gen")), out, deps=[f"train_pp_{g}"]))
            out = f"{res}/geneval_{key}.json"
            jobs.append(Job(f"geneval_{key}", c_geneval(out, lora), out, deps=[f"train_pp_{g}"]))
    return jobs


# E8 (third review). ATTRIBUTE concepts: 8 pseudo-words, each a novel surface pattern rendered on 8
# objects (data/attr_concepts, src/render/blender_render_attr.py). Same closed-form activation patch
# and depth sweep as entry7g, scored by eval_attr.py on 4 objects never rendered with any attribute.
ATTR_ROOT = os.path.join(REPO, "data", "attr_concepts")
ATTR_WORDS = ["zorvic", "plenth", "quarnel", "vesquin", "trimbel", "glorfen", "nubrisk", "skavet"]
ATTR_LAYERS = [0, 3, 7, 10, 14, 21, 27, -1]
ATTR_PLACEBO = [3, 7]


def stage_attr(runs, ckpt, res):
    jobs = []
    bm = {}
    for d in ("gen", "und"):
        bm[d] = f"{runs}/attr_{d}/build_meta.json"
        cmd = [PY, "-m", "src.data_build.build_datasets", "--concepts_root", ATTR_ROOT,
               "--names", *ATTR_WORDS, "--direction", d, "--out_dir", f"{runs}/attr_{d}"]
        jobs.append(Job(f"build_attr_{d}", cmd, bm[d], needs_gpu=False))
    imgs = f"{runs}/attr_und/images"

    def ev(tag, lora, desc=False):
        out = f"{res}/attr16_{tag}.json"
        cmd = [PY, "-m", "src.eval.eval_attr", "--out", out, "--gpu", "0", "--n_gen", "16"]
        if lora:
            cmd += ["--lora_dir", lora]
        if desc:
            cmd += ["--desc"]
        jobs.append(Job(f"eval_attr_{tag}", cmd, out,
                        deps=[f"train_attr_{tag}"] if lora else []))

    ev("base", None)
    ev("desc", None, desc=True)      # ceiling: the pattern described in real words
    for layer, shuf in [(l, False) for l in ATTR_LAYERS] + [(l, True) for l in ATTR_PLACEBO]:
        tag = _entry_tag(layer)[3:] + ("_shuf" if shuf else "")
        ck = f"{ckpt}/attr_{tag}"
        ex = ["--max_steps", "-1", "--hidden_init", "address", "--hidden_layer", str(layer),
              "--anchor_weight", "1.0", "--task_weight", "0.0", "--anchor_layer", str(layer),
              "--anchor_images", imgs] + (["--hidden_shuffle"] if shuf else [])
        jobs.append(Job(f"train_attr_{tag}", c_train("gen", bm["gen"], "both", ck,
                                                     train_mode="hidden", extra=ex),
                        f"{ck}/hidden_state.pt", deps=["build_attr_gen", "build_attr_und"]))
        ev(tag, ck)
    return jobs


# E3. Production over the FULL 56-name pool (chance 1/56) instead of the group's 8.
def stage_prod56(runs, ckpt, res):
    jobs = []
    conds = [("base", None)]
    for g in REB_GROUPS:
        for tag in ("und_both", "gen_both", "und_attn", "und_ffn", "anconly_L14"):
            conds.append((f"{g}_{tag}", f"{ckpt}/s_{g}_{tag}"))
        for tag, _, _ in CARRIER_PM:
            conds.append((f"{g}_{tag}", f"{ckpt}/pm_{g}_{tag}"))
    for tag, ck in conds:
        out = f"{res}/prod56_{tag}.json"
        # concept images of the trained group only are scored, but the candidate pool is all 56
        names = ALL_NAMES if ck is None else GROUPS[tag.split("_")[0]]
        cmd = c_ctxfree(ALL_NAMES, out, ck)
        cmd += ["--score_names", *names] if ck is not None else []
        jobs.append(Job(f"prod56_{tag}", cmd, out))
    return jobs



STAGES = {"carrier_pm": stage_carrier_pm, "decouple": stage_decouple, "forget": stage_forget,
          "prod56": stage_prod56, "curve": stage_curve, "prior": stage_prior, "attr": stage_attr,
          "main": stage_main, "controls": stage_controls, "capacity": stage_capacity,
          "entry7g": stage_entry7g,
          "scale": stage_scale, "finegrained": stage_finegrained,
          "downstream": stage_downstream, "anchor_only": stage_anchor_only,
          "substrate": stage_substrate, "recipe": stage_recipe, "anchor": stage_anchor,
          "variance": stage_variance,
          "anchor_depth": stage_anchor_depth, "entry": stage_entry, "cliff": stage_cliff,
          "placement": stage_placement, "datasize": stage_datasize,
          "embed": stage_embed, "method": stage_method}


# ---- scheduler ---------------------------------------------------------------
def run_job(job, gpu, logdir):
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    env["TOKENIZERS_PARALLELISM"] = "false"
    # reduce fragmentation OOMs (text-only CE packing sits near the 80GB ceiling)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.makedirs(logdir, exist_ok=True)
    log = os.path.join(logdir, f"{job.jid}.log")
    t0 = time.time()
    with open(log, "w") as f:
        f.write(f"# CMD: {' '.join(job.cmd)}\n# GPU: {gpu}\n\n")
        f.flush()
        rc = subprocess.run(job.cmd, env=env, cwd=REPO,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


def resolve_shard(shard_arg):
    """Return (shard_index, num_shards) for multi-node runs.

    The cluster launcher gives every replica of a job the SAME command, so without sharding a
    master+worker job would run the identical job list twice instead of splitting it. `auto`
    derives the index from the environment: RANK if the framework exported it, else the pod
    hostname (`...-master-0` -> 0, `...-worker-<k>` -> k+1, single-node `...-task-0` -> 0).
    """
    if shard_arg and shard_arg != "auto":
        i, n = shard_arg.split("/")
        return int(i), int(n)
    import socket

    def env_int(key, default):
        # the launcher exports WORLD_SIZE and RANK as EMPTY strings on single-node jobs, so
        # int(os.environ.get(key, "1")) raises ValueError and kills the run before any GPU work.
        # Treat empty / non-numeric as absent.
        v = (os.environ.get(key) or "").strip()
        try:
            return int(v)
        except ValueError:
            return default

    n = env_int("WORLD_SIZE", 1)
    rank = env_int("RANK", -1)
    if rank >= 0:
        return rank, n
    host = socket.gethostname()
    m = re.search(r"-worker-(\d+)$", host)
    if m:
        return int(m.group(1)) + 1, n
    return 0, n


def assign_shards(jobs, idx, num):
    """Deterministically assign each job to a shard; returns the set of job ids this rank owns.

    Sharding is per-job (a stable hash of the job id), NOT per dependency chain: the method stage's
    chains all converge on shared prerequisites, so chain-level splitting would leave one giant
    component and no parallelism. Cross-shard dependencies are handled instead by waiting on the
    dependency's OUTPUT FILE on the shared /data mount (see schedule) — every job is already
    idempotent and writes a single marker, which makes the filesystem a sufficient barrier.
    """
    if num <= 1:
        return {j.jid for j in jobs}
    mine = set()
    for j in jobs:
        h = int(hashlib.md5(j.jid.encode()).hexdigest()[:8], 16)
        if h % num == idx:
            mine.add(j.jid)
    return mine


def schedule(jobs, gpus, logdir, mine=None):
    by_id = {j.jid: j for j in jobs}
    mine = mine if mine is not None else {j.jid for j in jobs}
    # jobs owned by another rank: never launched here, considered satisfied once their output
    # appears on the shared filesystem.
    external = {j.jid for j in jobs if j.jid not in mine}
    remaining = {j.jid for j in jobs if not j.done and j.jid in mine}
    done = {j.jid for j in jobs if j.done}
    for j in jobs:
        if j.done:
            print(f"[skip] {j.jid} (exists)")
    if external:
        print(f"[shard] running {len(remaining)} of {len(jobs)} jobs; "
              f"{len(external)} owned by other ranks", flush=True)
    gpu_pool = queue.Queue()
    for g in gpus:
        gpu_pool.put(g)
    lock = threading.Lock()
    failed = {}
    threads = []

    def launch(job, gpu):
        rc, dt = run_job(job, gpu, logdir)
        with lock:
            if gpu is not None:
                gpu_pool.put(gpu)
            if rc == 0 and job.done_check():
                done.add(job.jid)
                print(f"[ok]   {job.jid}  ({dt:.0f}s, gpu{gpu})", flush=True)
            else:
                failed[job.jid] = rc
                print(f"[FAIL] {job.jid}  rc={rc} ({dt:.0f}s, gpu{gpu}) -> {logdir}/{job.jid}.log",
                      flush=True)

    # add a done_check bound method
    for j in jobs:
        j.done_check = (lambda jj: (lambda: os.path.exists(jj.produces)
                                    and os.path.getsize(jj.produces) > 0))(j)

    while remaining:
        progressed = False
        with lock:
            # a dependency owned by another rank counts as done once its marker file lands
            for d in external - done:
                if by_id[d].done_check():
                    done.add(d)
                    print(f"[peer]  {d} completed on another rank", flush=True)
            ready = [jid for jid in list(remaining)
                     if all(d in done for d in by_id[jid].deps)
                     and not any(d in failed for d in by_id[jid].deps)]
            # drop jobs whose deps failed (only our own failures — a peer's job never lands here)
            for jid in list(remaining):
                if any(d in failed for d in by_id[jid].deps):
                    remaining.discard(jid)
                    failed[jid] = -1
                    print(f"[skip] {jid} (dep failed)")
        for jid in ready:
            job = by_id[jid]
            gpu = None
            if job.needs_gpu:
                try:
                    gpu = gpu_pool.get(timeout=0.5)
                except queue.Empty:
                    continue
            with lock:
                if jid not in remaining:
                    if gpu is not None:
                        gpu_pool.put(gpu)
                    continue
                remaining.discard(jid)
            t = threading.Thread(target=launch, args=(job, gpu))
            t.start()
            threads.append(t)
            progressed = True
        if not progressed:
            time.sleep(1.0)
        # reap finished threads
        threads = [t for t in threads if t.is_alive()]
        if not remaining:
            break
    for t in threads:
        t.join()
    return done, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES.keys()))
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--root", default="data/exp")
    ap.add_argument("--group", default="g0", choices=["g0", "g1", "g2"],
                    help="concept group for the capacity stage (g1 is the replication)")
    ap.add_argument("--groups", default=None,
                    help="comma list of concept groups for the rebuttal stages (default g0..g6)")
    ap.add_argument("--only", default=None,
                    help="regex on job ids: run only matching jobs (others count as external, i.e. "
                         "done once their output exists), e.g. to submit training and eval as two "
                         "Slurm arrays chained with --dependency")
    ap.add_argument("--shard", default=None,
                    help="'auto' (derive rank from RANK/hostname) or 'i/N'. Splits the job list "
                         "across the replicas of a multi-node cluster job, which all receive the "
                         "same command.")
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]

    runs = os.path.join(REPO, args.root, "runs")
    ckpt = os.path.join(REPO, args.root, "ckpt")
    # the method stage is a separate deliverable (§3.5) with its own tables, so it gets its own
    # results dir; every measurement stage keeps writing into results/main as before.
    res = os.path.join(REPO, "results",
                       {"method": "method", "capacity": "capacity",
                        "recipe": "recipe", "anchor": "anchor",
                        "variance": "variance",
                        "anchor_depth": "anchor", "cliff": "anchor",
                        "entry": "entry", "entry7g": "entry7g", "scale": "scale",
                        "finegrained": "finegrained",
                        "anchor_only": "anchor",
                        "downstream": "downstream",
                        "carrier_pm": "rebuttal", "decouple": "rebuttal", "forget": "rebuttal",
                        "prod56": "rebuttal", "curve": "rebuttal", "prior": "rebuttal", "attr": "rebuttal"}.get(args.stage, "main"))
    logdir = os.path.join(REPO, "logs", "exp", args.stage)
    for d in (runs, ckpt, res, logdir):
        os.makedirs(d, exist_ok=True)

    if args.groups:
        REB_GROUPS[:] = [x for x in args.groups.split(",") if x]
    if args.stage == "capacity":
        jobs = STAGES[args.stage](runs, ckpt, res, group=args.group)
    else:
        jobs = STAGES[args.stage](runs, ckpt, res)
    idx, num = resolve_shard(args.shard) if args.shard else (0, 1)
    if args.only:
        import re
        jobs_sel = [j for j in jobs if re.search(args.only, j.jid)]
        mine = assign_shards(jobs_sel, idx, num)
    else:
        mine = assign_shards(jobs, idx, num)
    import socket
    print(f"[stage {args.stage}] {len(jobs)} jobs, {len(gpus)} GPUs, "
          f"shard {idx}/{num} on {socket.gethostname()}")
    t0 = time.time()
    done, failed = schedule(jobs, gpus, logdir, mine=mine)
    print(f"\n[stage {args.stage}] done={len(done)} failed={len(failed)} "
          f"in {(time.time()-t0)/60:.1f} min")
    if failed:
        print("FAILED:", {k: v for k, v in failed.items()})


if __name__ == "__main__":
    main()
