# Copyright 2026. Concept-injection project.
# Central BAGEL loader shared by training and evaluation.
#
# Unlike bagel/app.py (which uses accelerate device_map dispatch for multi-GPU
# *inference*), this loader places the full model on a single GPU with weights
# requiring grad, so we can attach LoRA and back-prop. A 7B MoT model in bf16 is
# ~30GB of params (und + gen experts), fitting comfortably on one 80GB A800
# together with LoRA optimiser state and the (tiny, packed) activations.

import os
import sys
import torch

# make the vendored BAGEL repo importable
BAGEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bagel")
if BAGEL_DIR not in sys.path:
    sys.path.insert(0, BAGEL_DIR)

from safetensors.torch import load_file  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402

from data.data_utils import add_special_tokens  # noqa: E402
from data.transforms import ImageTransform  # noqa: E402
from modeling.autoencoder import load_ae  # noqa: E402
from modeling.bagel import (  # noqa: E402
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
    SiglipVisionConfig, SiglipVisionModel,
)
from modeling.qwen2 import Qwen2Tokenizer  # noqa: E402


DEFAULT_MODEL_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "BAGEL-7B-MoT")
# BAGEL released config: latent grid up to 64 (max_latent_size), matches app.py.
MAX_LATENT_SIZE = 64


def build_bagel_skeleton(model_path, max_latent_size=MAX_LATENT_SIZE,
                         visual_gen=True, visual_und=True):
    """Build the (meta-device) Bagel module + configs, mirroring bagel/app.py.

    `visual_gen`/`visual_und` gate the generation (VAE latent) and understanding
    (ViT) branches. For single-direction injection we build only the branch the
    training data exercises, so homogeneous batches never hit an unbuilt/None path:
      G-inject : visual_gen=True,  visual_und=False  (pure T2I data)
      U-inject : visual_gen=False, visual_und=True   (pure VLM data)
      C2 text  : visual_gen=False, visual_und=False  (pure text)
    LoRA is always attached to the shared language_model, so what one direction
    updates is later read by the other direction at eval (full model).
    """
    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = None
    if visual_und:
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers -= 1  # select_layer=-2 convention

    vae_model, vae_config = (None, None)
    if visual_gen:
        vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=visual_gen,
        visual_und=visual_und,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=max_latent_size,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config) if visual_und else None
        model = Bagel(language_model, vit_model, config)
        if visual_und:
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    return model, vae_model, config, llm_config, vit_config


def load_tokenizer(model_path):
    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    return tokenizer, new_token_ids


def build_transforms():
    """(vae_transform, vit_transform) exactly as bagel/app.py."""
    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)
    return vae_transform, vit_transform


def load_bagel_for_training(model_path=DEFAULT_MODEL_PATH, device="cuda:0",
                            dtype=torch.bfloat16, max_latent_size=MAX_LATENT_SIZE,
                            visual_gen=True, visual_und=True):
    """Load the model onto one device with float params (grad-capable).

    Returns (model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform).
    `vae_model` is None when visual_gen=False. The VAE (when present) stays frozen.
    """
    model, vae_model, config, _, _ = build_bagel_skeleton(
        model_path, max_latent_size, visual_gen=visual_gen, visual_und=visual_und)
    state = load_file(os.path.join(model_path, "ema.safetensors"))
    # assign=True materialises meta tensors from the checkpoint tensors directly.
    model.load_state_dict(state, strict=False, assign=True)
    # Any params still on meta (not in ckpt) would break training; surface them.
    still_meta = [n for n, p in model.named_parameters() if p.is_meta]
    if still_meta:
        raise RuntimeError(f"{len(still_meta)} params left on meta after load, e.g. {still_meta[:5]}")
    model = model.to(device=device, dtype=dtype)
    model.train()

    if vae_model is not None:
        vae_model = vae_model.to(device=device, dtype=torch.float32).eval()
        for p in vae_model.parameters():
            p.requires_grad = False

    tokenizer, new_token_ids = load_tokenizer(model_path)
    vae_transform, vit_transform = build_transforms()
    return model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform


def load_bagel_for_inference(model_path=DEFAULT_MODEL_PATH, device="cuda:0",
                             dtype=torch.bfloat16, max_latent_size=MAX_LATENT_SIZE,
                             lora_dir=None):
    """Load the FULL unified model for evaluation, optionally with a trained LoRA.

    `lora_dir` is a directory written by our trainer (lora_state.pt + lora_meta.json).
    The same placement is re-injected into the full model's language_model and the
    saved LoRA weights are loaded, so an adapter trained in ONE direction is evaluated
    with BOTH branches active (the cross-task transfer measurement).
    """
    model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform = \
        load_bagel_for_training(model_path, device, dtype, max_latent_size,
                                visual_gen=True, visual_und=True)

    if lora_dir is not None:
        import json
        with open(os.path.join(lora_dir, "lora_meta.json")) as f:
            lm = json.load(f)
        if lm.get("train_mode") == "hidden":
            # activation-only injection: no weight is touched at all. The returned injector holds
            # the hooks, so it is stashed on the model to keep it alive for the caller's lifetime.
            from src.train.hidden_ti import load_hidden
            # object.__setattr__ so nn.Module never sees it as a child (it holds `model`)
            object.__setattr__(model, "_hidden_injector",
                               load_hidden(model, tokenizer, lora_dir, device))
        elif lm.get("train_mode") == "embed":
            # C4 control: overwrite the input token embeddings with the trained ones.
            emb_state = torch.load(os.path.join(lora_dir, "embed_state.pt"), map_location="cpu")
            with torch.no_grad():
                w = model.language_model.get_input_embeddings().weight
                w.copy_(emb_state["embed_tokens.weight"].to(w.dtype))
        else:
            from peft import LoraConfig, inject_adapter_in_model
            from src.train.lora_utils import build_lora_spec
            # a capacity-sweep checkpoint stores rank_und/rank_gen >= 0 and a synthetic
            # placement tag; rebuild the split-rank spec so the shapes match the saved tensors.
            ru, rg = lm.get("rank_und", -1), lm.get("rank_gen", -1)
            split = (ru >= 0 and rg >= 0)
            targets, r0, a0, rp, ap = build_lora_spec(
                model.language_model, lm["placement"], lm["rank"], lm["alpha"],
                rank_und=ru if split else None, rank_gen=rg if split else None,
                layers=tuple(lm["lora_layers"]) if lm.get("lora_layers") else None)
            cfg = LoraConfig(r=r0, lora_alpha=a0, lora_dropout=0.0, bias="none",
                             target_modules=targets, task_type=None,
                             rank_pattern=rp, alpha_pattern=ap)
            inject_adapter_in_model(cfg, model.language_model)
            lora_state = torch.load(os.path.join(lora_dir, "lora_state.pt"), map_location="cpu")
            missing, unexpected = model.language_model.load_state_dict(lora_state, strict=False)
            assert not unexpected, f"unexpected LoRA keys: {unexpected[:4]}"
        model = model.to(device=device, dtype=dtype)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform


def _wrap_prepare_to_device(model, device):
    """BAGEL's InterleaveInferencer assumes accelerate device-dispatch hooks move
    inputs onto the model's device. Our single-device load has no such hooks, so we
    wrap each `prepare_*` method to move its returned tensors to `device`."""
    import functools

    def wrap(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            out = fn(*args, **kwargs)
            def mv(d):
                return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}
            if isinstance(out, tuple):
                return (mv(out[0]),) + out[1:]
            if isinstance(out, dict):
                return mv(out)
            return out
        return wrapped

    for name in ("prepare_prompts", "prepare_vae_images", "prepare_vit_images",
                 "prepare_vae_latent", "prepare_vae_latent_cfg", "prepare_start_tokens"):
        if hasattr(model, name):
            setattr(model, name, wrap(getattr(model, name)))
    return model


def build_inferencer(model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform,
                     device=None):
    """Wrap a loaded model in BAGEL's InterleaveInferencer (T2I + VQA)."""
    from inferencer import InterleaveInferencer
    if device is None:
        device = next(model.parameters()).device
    _wrap_prepare_to_device(model, device)
    return InterleaveInferencer(
        model=model, vae_model=vae_model, tokenizer=tokenizer,
        vae_transform=vae_transform, vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )
