# LoRA placement for BAGEL's Mixture-of-Transformers (MoT) — the RQ4 lever.
#
# BAGEL's MoT decoder layer keeps SEPARATE projections for the two experts:
#   understanding/text expert : self_attn.{q,k,v,o}_proj      , mlp.{gate,up,down}_proj
#   generation expert         : self_attn.{q,k,v,o}_proj_moe_gen, mlp_moe_gen.{gate,up,down}_proj
# The two experts attend in a shared attention op but never share projection weights.
# Placing LoRA on one expert vs the other lets us ask (RQ4): when we inject a concept
# via generation but only adapt the *generation* expert (text pathway frozen), does the
# G->U transfer vanish?  That isolates "shared attention space" from "text-pathway update".
#
# PEFT matches target modules by suffix, which cannot distinguish `mlp.gate_proj` from
# `mlp_moe_gen.gate_proj`. So we enumerate EXACT module names by walking the model and
# hand them to LoraConfig(target_modules=[...]) (PEFT matches full names exactly).

import re

import torch.nn as nn

# suffix tags identifying each group of Linear projections
_GEN_ATTN = ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen")
_UND_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
_GEN_MLP_PARENT = "mlp_moe_gen"
_UND_MLP_PARENT = "mlp"

PLACEMENTS = ("gen", "und", "both", "attn", "attn_gen", "attn_und", "mlp", "ffn_gen", "ffn_und")


def _is_gen_attn(name):
    return any(name.endswith(s) for s in _GEN_ATTN)


def _is_und_attn(name):
    # und attn projections end in q_proj/.../o_proj but NOT the _moe_gen variants
    return any(name.endswith(s) for s in _UND_ATTN) and not _is_gen_attn(name)


def _is_gen_mlp(name):
    return f".{_GEN_MLP_PARENT}." in ("." + name + ".")


def _is_und_mlp(name):
    return (f".{_UND_MLP_PARENT}." in ("." + name + ".")) and not _is_gen_mlp(name)


def _layer_index(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def get_lora_target_modules(language_model, placement, layers=None):
    """Return exact Linear module names inside `language_model` for a placement.

    `language_model` is the Qwen2ForCausalLM sub-module that PEFT will wrap, so names
    are relative to it (e.g. "model.layers.0.self_attn.q_proj_moe_gen").
    """
    assert placement in PLACEMENTS, f"unknown placement {placement!r}, choose from {PLACEMENTS}"
    targets = []
    for name, module in language_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        gen_attn, und_attn = _is_gen_attn(name), _is_und_attn(name)
        gen_mlp, und_mlp = _is_gen_mlp(name), _is_und_mlp(name)
        if not (gen_attn or und_attn or gen_mlp or und_mlp):
            continue  # skip lm_head, embeddings, etc.
        if layers is not None:
            # `layers` = (first, last) inclusive: restrict the adapter to those decoder blocks, so
            # the trainable prefix can be varied independently of where an objective is read.
            li = _layer_index(name)
            if li is None or not (layers[0] <= li <= layers[1]):
                continue

        keep = False
        if placement == "gen":
            keep = gen_attn or gen_mlp
        elif placement == "und":
            keep = und_attn or und_mlp
        elif placement == "both":
            keep = True
        elif placement == "attn":
            keep = gen_attn or und_attn
        elif placement == "attn_gen":
            keep = gen_attn
        elif placement == "attn_und":
            keep = und_attn
        elif placement == "mlp":
            keep = gen_mlp or und_mlp
        elif placement == "ffn_gen":
            keep = gen_mlp
        elif placement == "ffn_und":
            keep = und_mlp
        if keep:
            targets.append(name)
    if not targets:
        raise RuntimeError(f"no target modules matched for placement={placement}")
    return targets


# ---- constant-budget capacity allocation (the RQ6 lever) ---------------------
#
# The placement ablation (RQ4) only compares three discrete corners: all capacity on the text
# expert, all on the generation expert, or a double-budget "both". That leaves the causal question
# open, because "gen-only transfers nothing" is compatible with "the gen expert cannot store the
# concept at all". The sweep below holds the TOTAL adapter budget fixed at r_und + r_gen = R and
# slides it between the two experts. BAGEL's two experts are shape-identical (MoT duplicates the
# whole transformer), and both are targeted at the same 7 Linear projections per layer, so the
# trainable parameter count is a function of r_und + r_gen only -- constant along the sweep. The
# trainer asserts this.
#
# PEFT expresses per-module ranks with `rank_pattern`, whose keys are matched by
# `re.match(rf".*\.{key}$", module_name)`. Only the generation-expert keys are listed, and none of
# them can match an understanding-expert module name, so the base `r` applies to the text expert.
_GEN_PATTERN_KEYS = ("q_proj_moe_gen", "k_proj_moe_gen", "v_proj_moe_gen", "o_proj_moe_gen",
                     r"mlp_moe_gen\.gate_proj", r"mlp_moe_gen\.up_proj", r"mlp_moe_gen\.down_proj")


def build_lora_spec(language_model, placement, rank, alpha, rank_und=None, rank_gen=None,
                    layers=None):
    """Return (targets, base_rank, base_alpha, rank_pattern, alpha_pattern).

    With rank_und/rank_gen given, `placement` is ignored and the split-rank spec is built; the
    alpha/rank ratio of the uniform config is preserved on each side so the effective update
    scale (alpha/r) is identical across allocations and equal to the uniform runs'.
    """
    if rank_und is None or rank_gen is None:
        return get_lora_target_modules(language_model, placement, layers), rank, alpha, {}, {}

    assert rank_und >= 0 and rank_gen >= 0 and (rank_und + rank_gen) > 0, \
        f"bad allocation r_und={rank_und} r_gen={rank_gen}"
    scale = alpha / rank                      # 2.0 for the paper's r=32 / alpha=64 setting
    if rank_gen == 0:
        t = get_lora_target_modules(language_model, "und", layers)
        return t, rank_und, int(scale * rank_und), {}, {}
    if rank_und == 0:
        t = get_lora_target_modules(language_model, "gen", layers)
        return t, rank_gen, int(scale * rank_gen), {}, {}
    t = get_lora_target_modules(language_model, "both", layers)
    rp = {k: rank_gen for k in _GEN_PATTERN_KEYS}
    ap = {k: int(scale * rank_gen) for k in _GEN_PATTERN_KEYS}
    return t, rank_und, int(scale * rank_und), rp, ap


def summarize_targets(targets):
    """Group by (suffix pattern) for a compact log."""
    from collections import Counter
    def bucket(n):
        for s in _GEN_ATTN + _UND_ATTN:
            if n.endswith(s):
                return s
        if _GEN_MLP_PARENT in n:
            return f"{_GEN_MLP_PARENT}.{n.split('.')[-1]}"
        return f"{_UND_MLP_PARENT}.{n.split('.')[-1]}"
    return dict(Counter(bucket(n) for n in targets))
