# Show-o2-1.5B loader for the concept-injection experiment (mirrors Harmon/inject/loader.py).
#
# Builds the Showo2Qwen2_5 model (shared Qwen2.5-1.5B transformer + SigLIP semantic
# layers + generation projector + flow-matching diffusion head), the Wan2.1 VAE, and the
# Qwen2.5 tokenizer, then attaches LoRA to a chosen placement.  For the transfer test the
# only trainable placement we use is "llm" = LoRA on the SHARED transformer blocks
# (showo.model.layers.*), so a concept learned by one direction is forced onto the other.
#
# Run everything with cwd = the show-o2 repo root (so `models.` / `transport.` resolve).
import os

# All weights are local; force offline so from_pretrained never tries the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
# Harmless fallback if some HF call still slips through.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from types import SimpleNamespace

import torch

from models import Showo2Qwen2_5, WanVAE           # noqa: E402  (repo packages)
from models.misc import get_text_tokenizer          # noqa: E402

# ---- local weight artifacts (all on /data) --------------------------------------
SHOWO2_DIR = os.path.join(os.environ.get("UMM_MODELS", "models"), "show-o2-1.5B")                 # config.json + pytorch_model.bin
WAN_VAE = os.path.join(os.environ.get("UMM_MODELS", "models"), "show-o2-deps/Wan2.1_VAE.pth")     # Wan2.1 3D causal VAE
QWEN = os.path.join(os.environ.get("UMM_MODELS", "models"), "ms_cache/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master")
SIGLIP = os.path.join(os.environ.get("UMM_MODELS", "models"),
                      "ms_cache/models/AI-ModelScope--siglip-so400m-patch14-384/snapshots/master")

# Native Show-o2-1.5B geometry (432x432 demo cfg, configs/showo2_1.5b_demo_432x432.yaml).
RESOLUTION = 432
PATCH_SIZE = 2
IMAGE_LATENT_DIM = 16
LATENT_HW = 27                       # 432 / 8 (VAE downsample) / 2 (patch) = 27  -> 27*27 = 729 tokens
NUM_IMAGE_TOKENS_BASE = LATENT_HW * LATENT_HW           # 729 real image tokens
# add_time_embeds=True -> one extra slot per image is packed in the sequence (the time embed).
# The datasets/inference pack `num_*_image_tokens + 1` img_pad tokens (see inference_t2i.py:98,
# train_stage_one.py:182-188), so the modality span length is 730 while the encoder still emits 729.
NUM_T2I_IMAGE_TOKENS = NUM_IMAGE_TOKENS_BASE + 1        # 730
NUM_MMU_IMAGE_TOKENS = NUM_IMAGE_TOKENS_BASE + 1        # 730
MAX_SEQ_LEN = 1024
MAX_TEXT_LEN = MAX_SEQ_LEN - NUM_T2I_IMAGE_TOKENS - 4   # room for bos/boi/eoi/eos (misc.prepare_gen_input)

# Transport (flow-matching) config, copied from configs/showo2_1.5b_demo_432x432.yaml.
TRANSPORT_CFG = dict(
    path_type="Linear", prediction="velocity", loss_weight=None,
    train_eps=None, sample_eps=None, snr_type="lognorm", do_shift=True,
    sampling_method="euler", atol=1e-6, rtol=1e-3, reverse=False,
    time_shifting_factor=3.0,
)
GUIDANCE_SCALE = 5.0
NUM_INFERENCE_STEPS = 50
UND_MAX_T0 = 1.0    # understanding conditioning: t=1.0 => clean latent, no noise (train_stage_one.py:372/379)


def build_showo2(device="cuda:0", dtype=torch.bfloat16):
    """Build Showo2Qwen2_5 + Wan2.1 VAE + tokenizer with real (local) weights on one device.

    Returns (model, vae_model, tokenizer, cfg) where cfg is a SimpleNamespace of the
    geometry / special-token ids / transport config the data & eval modules need.

    Build path mirrors inference_t2i.py:76-90 / inference_mmu.py:63-77 exactly, except we
    override the three repo-id paths baked into the checkpoint's config.json
    (llm_model_path='Qwen/...', clip_pretrained_model_path='google/...') with LOCAL dirs, and
    flip load_from_showo=True so the LLM backbone is built empty from config (its real weights
    come from the show-o2 .bin) instead of downloading the Qwen2.5 weights.  diffusers'
    ConfigMixin.extract_init_dict lets these kwargs override config.json (verified: kwargs win).
    """
    # Wan2.1 VAE: encode pixels->latent (MMU condition & T2I target) and decode latent->pixels.
    vae_model = WanVAE(vae_pth=WAN_VAE, dtype=dtype, device=device)

    # Tokenizer: Qwen2.5 + Show-o special tokens ([PAD], <image>, <|vid_start|>, <|vid_end|>).
    tokenizer, showo_token_ids = get_text_tokenizer(
        QWEN, add_showo_tokens=True, return_showo_token_ids=True, llm_name="qwen2_5")

    # NOTE: we deliberately do NOT override llm_vocab_size — config.json (151669) is authoritative
    # for the checkpoint's embedding matrix; len(tokenizer) equals it by construction.
    model = Showo2Qwen2_5.from_pretrained(
        SHOWO2_DIR,
        use_safetensors=False,          # checkpoint is pytorch_model.bin
        load_from_showo=True,           # build empty Qwen2 from config; weights come from the .bin
        llm_model_path=QWEN,            # local dir for AutoConfig (LLM architecture)
        clip_pretrained_model_path=SIGLIP,   # local dir for SigLIP semantic-layer init
    ).to(device)
    model.to(dtype)
    model.eval()

    cfg = SimpleNamespace(
        resolution=RESOLUTION,
        patch_size=PATCH_SIZE,
        image_latent_dim=IMAGE_LATENT_DIM,
        latent_height=LATENT_HW,
        latent_width=LATENT_HW,
        num_t2i_image_tokens=NUM_T2I_IMAGE_TOKENS,
        num_mmu_image_tokens=NUM_MMU_IMAGE_TOKENS,
        max_seq_len=MAX_SEQ_LEN,
        max_text_len=MAX_TEXT_LEN,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_INFERENCE_STEPS,
        und_max_t0=UND_MAX_T0,
        transport=dict(TRANSPORT_CFG),
        # special token ids
        bos_id=showo_token_ids["bos_id"],
        eos_id=showo_token_ids["eos_id"],
        boi_id=showo_token_ids["boi_id"],
        eoi_id=showo_token_ids["eoi_id"],
        pad_id=tokenizer.pad_token_id,
        img_pad_id=showo_token_ids["img_pad_id"],
        img_id=showo_token_ids["img_id"],
        showo_token_ids=showo_token_ids,
        dtype=dtype,
        device=device,
    )
    return model, vae_model, tokenizer, cfg


# ---- LoRA placement (Show-o2 module-name patterns) ------------------------------
# SHARED transformer (used by BOTH understanding and generation forward):
#   showo.model.layers.{i}.self_attn.{q,k,v,o}_proj  and  .mlp.{gate,up,down}_proj
# UND-only:  image_embedder_und / und_trans / position_embedding (SigLIP block)
# GEN-only:  diffusion_head_* / diff_proj / time_embed_proj / image_embedder_gen
# For the transfer experiment we LoRA only the shared blocks (placement="llm").
_LLM_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


def showo2_lora_targets(model, placement):
    """Return the list of module names to wrap with LoRA for the given placement."""
    import torch.nn as nn
    names = []
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        # shared Qwen backbone transformer blocks
        is_llm = n.startswith("showo.model.layers.") and n.rsplit(".", 1)[-1] in _LLM_PROJ_NAMES
        if placement == "llm" and is_llm:
            names.append(n)
    return names


def attach_lora(model, placement="llm", rank=32, alpha=64, dropout=0.05):
    """Inject LoRA adapters and freeze every non-LoRA parameter (peft, like Harmon)."""
    from peft import LoraConfig, inject_adapter_in_model
    targets = showo2_lora_targets(model, placement)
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
