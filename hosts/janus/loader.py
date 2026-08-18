# Janus-Pro-1B loader for the concept-injection experiment (mirrors Harmon/inject/loader.py
# and Show-o/show-o2/inject/loader.py).
#
# Builds the MultiModalityCausalLM (decoupled-encoder VLM: SigLIP understanding path,
# LlamaGen-VQ generation path, and a SHARED stock LlamaForCausalLM), plus the VLChatProcessor
# (tokenizer + VLMImageProcessor), then attaches LoRA to a chosen placement.  For the transfer
# test the only trainable placement we use is "llm" = LoRA on the SHARED transformer blocks
# (language_model.model.layers.*), so a concept learned by one direction is forced onto the other.
#
# Run everything with cwd = the Janus repo root (so `janus.` imports resolve).
import os

# All weights are local; force offline so from_pretrained never touches the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoConfig, AutoModelForCausalLM

# Importing the janus package registers MultiModalityConfig -> MultiModalityCausalLM with
# AutoModelForCausalLM (janus/models/modeling_vlm.py:266-272), so from_pretrained resolves it.
from janus.models import MultiModalityCausalLM, VLChatProcessor  # noqa: F401  (registration)

MODEL_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "Janus-Pro-1B")

# Janus-Pro-1B geometry (config.json / spec §0):
IMG_SIZE = 384                 # both directions (SigLIP@384 -> 576 patches; VQ@384 -> 576 tokens)
PATCH_SIZE = 16                # VQ downsample x16 => 384/16 = 24
GRID = IMG_SIZE // PATCH_SIZE  # 24
NUM_IMAGE_TOKENS = GRID * GRID  # 576  (per image; both und placeholders and gen VQ ids)
CODEBOOK_SIZE = 16384          # LlamaGen VQ codebook (gen_head output dim)
VQ_EMBED_DIM = 8               # gen codebook embed dim (decode_code `shape` channel arg)
HIDDEN = 2048                  # LLaMA hidden size


def build_janus(device="cuda:0", dtype=torch.bfloat16, model_path=MODEL_PATH,
                attn_implementation="sdpa"):
    """Build MultiModalityCausalLM + VLChatProcessor + tokenizer with real (local) weights.

    Returns (vl_gpt, vl_chat_processor, tokenizer).

    Mirrors inference.py:28-34 (and generation_inference.py:30-36) except we point at a LOCAL
    path and set the SHARED LLM's attention implementation to `sdpa` by default: `sdpa` is the
    robust choice for training with inputs_embeds + a 2-D attention_mask (padding), avoids
    flash-attn 2.7.4 dtype/version friction, and still runs on CPU for import checks.  Pass
    attn_implementation="flash_attention_2" for max throughput once verified, or "eager" as a
    fallback.  NOTE: the LLM is `LlamaForCausalLM(language_config)` built inside the custom
    model, so the attn impl has to be set on the *nested* language_config, not the top config.
    """
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if attn_implementation is not None:
        # LlamaForCausalLM(language_config) reads language_config._attn_implementation at __init__.
        try:
            config.language_config._attn_implementation = attn_implementation
        except Exception:
            setattr(config.language_config, "_attn_implementation", attn_implementation)

    vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_path)
    tokenizer = vl_chat_processor.tokenizer  # LlamaTokenizerFast

    vl_gpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
        model_path, config=config, trust_remote_code=True, torch_dtype=dtype)
    vl_gpt = vl_gpt.to(dtype).to(device).eval()
    return vl_gpt, vl_chat_processor, tokenizer


# ---- LoRA placement (Janus module-name patterns) --------------------------------
# SHARED transformer (used by BOTH understanding and generation forward):
#   language_model.model.layers.{0..23}.self_attn.{q,k,v,o}_proj
#   language_model.model.layers.{0..23}.mlp.{gate,up,down}_proj
# UND-only  (freeze): vision_model.* , aligner.*
# GEN-only  (freeze): gen_vision_model.* , gen_aligner.* , gen_embed , gen_head
# Also frozen for the transfer test: language_model.model.embed_tokens , language_model.lm_head.
# For the transfer experiment we LoRA only the shared blocks (placement="llm").
_LLM_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


def janus_lora_targets(model, placement):
    """Return the list of module names to wrap with LoRA for the given placement.

    Only `llm` is meaningful for the transfer test.  We match on the FULL module name so LoRA
    can NEVER leak into the SigLIP tower or the VQ tokenizer (which also contain Linear layers
    with generic names): a target only qualifies if it lives under language_model.model.layers.*.
    """
    import torch.nn as nn
    names = []
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        is_llm = (n.startswith("language_model.model.layers.")
                  and n.rsplit(".", 1)[-1] in _LLM_PROJ_NAMES)
        if placement == "llm" and is_llm:
            names.append(n)
    return names


def attach_lora(model, placement="llm", rank=32, alpha=64, dropout=0.05):
    """Inject LoRA adapters and freeze every non-LoRA parameter (peft, like Harmon/Show-o2)."""
    from peft import LoraConfig, inject_adapter_in_model
    targets = janus_lora_targets(model, placement)
    assert targets, f"no LoRA targets for placement={placement}"
    lcfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=targets, bias="none")
    inject_adapter_in_model(lcfg, model)
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return targets, n_train


def save_lora(model, out_dir, meta):
    import json
    os.makedirs(out_dir, exist_ok=True)
    state = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(state, os.path.join(out_dir, "lora_state.pt"))
    json.dump(meta, open(os.path.join(out_dir, "lora_meta.json"), "w"), indent=2)


def load_lora(model, lora_dir):
    import json
    meta = json.load(open(os.path.join(lora_dir, "lora_meta.json")))
    attach_lora(model, meta["placement"], meta["rank"], meta["alpha"])
    state = torch.load(os.path.join(lora_dir, "lora_state.pt"), map_location="cpu")
    info = model.load_state_dict(state, strict=False)
    assert not info.unexpected_keys, f"unexpected: {info.unexpected_keys[:5]}"
    return model
