# Build Show-o2-format training batches for single-direction concept injection.
#
#   GEN  (text2image): caption (with pseudo-name) is the CONDITION, the image is the TARGET.
#        -> pack [bos] + caption + [boi] + img_pad*N + [eoi] + [eos]  (misc.format_sequence_gen_qwen2_5)
#        -> VAE-encode the image, sample a flow-matching timestep t, build the noised latent
#           xt and velocity target ut with the transport path sampler, feed image_latents=xt,
#           image_labels=ut, t=t, text_labels=None  => forward returns loss_flow only.
#
#   UND  (image2text): the image is the CONDITION (clean VAE latent, t=1.0, no noise), the
#        answer text is the TARGET (CE on answer tokens, -100 elsewhere).
#        -> pack the Qwen2.5 chat template exactly like datasets/mmu_dataset.py (tuning stage),
#           feed image_latents=clean_latent, text_labels=<CE targets>, image_labels=None
#           => forward returns loss_ntp only.
#
# Everything below mirrors the real repo packing so the sequences are byte-for-byte what
# train_stage_one.py feeds the model; we only swap the data source for our concept renders.
import glob
import importlib.util as _ilu
import os
import random

import torch

# repo helpers (cwd = show-o2 root)
from datasets.utils import image_transform, format_sequence_gen_qwen2_5
from models import omni_attn_mask_naive
from transport import create_transport

# Import the main project's caption/QA templates by ABSOLUTE PATH: the package name `src`
# collides with the show-o2 repo layout, so we load the single module file directly (same
# trick as Harmon/inject/data.py).
_cap_path = os.path.join(os.environ.get("UMM_REPO", ".."), "src/data_build/captions.py")
_spec = _ilu.spec_from_file_location("bagel_captions", _cap_path)
_cap = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cap)
t2i_captions = _cap.t2i_captions
u_qa = _cap.u_qa
u_existence_pos = _cap.u_existence_pos
u_existence_neg = _cap.u_existence_neg
u_mcq_naming = _cap.u_mcq_naming

CONCEPTS = os.path.join(os.environ.get("UMM_REPO", ".."), "data/concepts_real")

# Qwen2.5 chat scaffold used by datasets/mmu_dataset.py tuning stage.
DEFAULT_SYSTEM_PROMPT = "system\nYou are a helpful assistant.<|im_end|>"
ROLE_A = "\n<|im_start|>user\n"
ROLE_B = "\n<|im_start|>assistant\n"
IGNORE_INDEX = -100


# ---- image / file helpers -------------------------------------------------------
def _train_images(name, max_imgs=0):
    imgs = sorted(glob.glob(os.path.join(CONCEPTS, name, "train", "*.png")))
    return imgs[:max_imgs] if max_imgs else imgs


def _load_pixels(path, resolution):
    """PIL -> [3,H,W] float in [-1,1] via the repo's center-crop transform (mean/std 0.5)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return image_transform(im, resolution=resolution)   # normalize=True, mean=std=0.5


# ---- understanding packing (mirror datasets/mmu_dataset.py format_multi_sequence_und_qwen2_5)
def pack_und_qwen2_5(question, answer, tok, cfg):
    """Pack ONE (image, question, answer) turn into Show-o2 MMU tuning format.

    Sequence (bos-prefixed):
      <|im_start|>system\nYou are a helpful assistant.<|im_end|>
      \n<|im_start|>user\n<boi><img_pad*N><eoi>\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>
    Labels: -100 on everything except the answer tokens + its trailing eos.
    Returns tensors (text_tokens, text_labels, modality_positions[1,2], text_mask, image_mask),
    all padded to cfg.max_seq_len.
    """
    bos, eos = cfg.bos_id, cfg.eos_id
    boi, eoi = cfg.boi_id, cfg.eoi_id
    pad, img_pad, img_id = cfg.pad_id, cfg.img_pad_id, cfg.img_id
    N = cfg.num_mmu_image_tokens
    max_seq_len = cfg.max_seq_len

    sys_ids = tok(DEFAULT_SYSTEM_PROMPT, add_special_tokens=False).input_ids
    role_a = tok(ROLE_A, add_special_tokens=False).input_ids
    role_b = tok(ROLE_B, add_special_tokens=False).input_ids

    # user content: "<image>\n{question}"  ("<image>" -> single img_id token)
    source_ids = tok("<image>\n" + question, add_special_tokens=False).input_ids
    target_ids = tok(answer + tok.eos_token, add_special_tokens=False).input_ids

    # tuning branch of mmu_dataset: wrap the user turn, prepend system prompt (first turn).
    source_ids = role_a + source_ids + [eos] + role_b
    source_ids = sys_ids + source_ids

    # expand the <image> placeholder into <boi> + img_pad*N + <eoi>
    image_id_index = source_ids.index(img_id)
    source_ids = (source_ids[:image_id_index]
                  + [boi] + [img_pad] * N + [eoi]
                  + source_ids[image_id_index + 1:])
    # cur_len == 1 (bos), +1 "for one <|im_start|> token" (mmu_dataset.py:125)
    modality_positions = [(1 + image_id_index + 1, N)]

    text_tokens = source_ids + target_ids
    text_labels = [IGNORE_INDEX] * len(source_ids) + list(target_ids)   # ignore the question
    text_labels = [IGNORE_INDEX] + text_labels
    text_tokens = [bos] + text_tokens

    text_labels = text_labels + [IGNORE_INDEX] * (max_seq_len - len(text_labels))
    text_tokens = text_tokens + [pad] * (max_seq_len - len(text_tokens))
    text_tokens = torch.tensor(text_tokens)[:max_seq_len]
    text_labels = torch.tensor(text_labels)[:max_seq_len]

    modality_positions = torch.tensor(modality_positions)
    text_mask = torch.where((text_tokens != img_pad) & (text_tokens != pad),
                            torch.ones_like(text_tokens), torch.zeros_like(text_tokens))
    image_mask = torch.where(text_tokens == img_pad,
                             torch.ones_like(text_tokens), torch.zeros_like(text_tokens))
    return text_tokens, text_labels, modality_positions, text_mask, image_mask


# ---- generation packing (thin wrapper over datasets/utils.format_sequence_gen_qwen2_5) ----
def pack_gen_qwen2_5(caption, tok, cfg):
    """Pack a caption into Show-o2 T2I format (image is the target; caption is unsupervised)."""
    text_tokens = tok(caption, add_special_tokens=False, truncation=True,
                      max_length=cfg.max_text_len).input_ids
    # system=("","",") like train_stage_one t2i loader -> system_token_len=0.
    system_tokens = tok(["", "", ""], add_special_tokens=False).input_ids
    return format_sequence_gen_qwen2_5(
        text_tokens, system_tokens, cfg.bos_id, cfg.eos_id, cfg.boi_id, cfg.eoi_id,
        cfg.pad_id, cfg.img_pad_id, cfg.num_t2i_image_tokens, cfg.max_seq_len, 0)


# ---- datasets -------------------------------------------------------------------
class GenDataset(torch.utils.data.Dataset):
    """text2image: (caption with pseudo-name) -> image."""

    def __init__(self, names, tokenizer, cfg, caps_per_img=6, max_imgs=0, seed=0):
        self.tok = tokenizer
        self.cfg = cfg
        self.items = []
        rng = random.Random(seed)
        for name in names:
            for p in _train_images(name, max_imgs):
                for c in t2i_captions(name, k=caps_per_img, rng=rng):
                    self.items.append((p, c))
        rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, cap = self.items[i]
        tt, tl, mp, tm, im = pack_gen_qwen2_5(cap, self.tok, self.cfg)
        return {"images": _load_pixels(path, self.cfg.resolution),
                "text_tokens": tt, "text_labels": tl, "modality_positions": mp,
                "text_masks": tm, "image_masks": im}


class UndDataset(torch.utils.data.Dataset):
    """image2text: image -> naming / existence / MCQ answer with pseudo-name."""

    def __init__(self, names, tokenizer, cfg, qa_per_img=2, max_imgs=0, seed=0):
        self.tok = tokenizer
        self.cfg = cfg
        self.items = []
        rng = random.Random(seed)
        for name in names:
            others = [n for n in names if n != name]
            for p in _train_images(name, max_imgs):
                qas = [u_qa(name, rng=rng) for _ in range(qa_per_img)]
                qas.append(u_existence_pos(name, rng=rng))
                if others:
                    qas.append(u_existence_neg(name, rng.choice(others), rng=rng))
                    qas.append(u_mcq_naming(name, others, rng=rng))
                for q, a in qas:
                    self.items.append((p, q, a))
        rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, q, a = self.items[i]
        tt, tl, mp, tm, im = pack_und_qwen2_5(q, a, self.tok, self.cfg)
        return {"images": _load_pixels(path, self.cfg.resolution),
                "text_tokens": tt, "text_labels": tl, "modality_positions": mp,
                "text_masks": tm, "image_masks": im}


def collate(batch):
    """Stack the fixed-length packed tensors (identical schema for gen and und)."""
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


# ---- forward-kwargs builders (the transport plan + omni mask live here) ----------
def make_transport(cfg):
    """create_transport with the demo config; seq_len=num_t2i_image_tokens (train_stage_one.py:340)."""
    t = cfg.transport
    return create_transport(
        path_type=t["path_type"], prediction=t["prediction"], loss_weight=t["loss_weight"],
        train_eps=t["train_eps"], sample_eps=t["sample_eps"], snr_type=t["snr_type"],
        do_shift=t["do_shift"], seq_len=cfg.num_t2i_image_tokens)


@torch.no_grad()
def _encode_latents(vae_model, pixel_values):
    """[B,3,H,W] pixels in [-1,1] -> [B,16,H/8,W/8] clean latent (WanVAE, add T=1 dim)."""
    if pixel_values.dim() == 4:
        pixel_values = pixel_values.unsqueeze(2)          # [B,3,1,H,W]
    latents = vae_model.sample(pixel_values)              # [B,16,1,h,w]
    return latents.squeeze(2)                             # [B,16,h,w]


def build_gen_kwargs(batch, model, vae_model, transport, cfg):
    """GENERATION forward kwargs (image is target).  Mirrors train_stage_one.py:345-446 (t2i)."""
    device, dtype = cfg.device, cfg.dtype
    text_tokens = batch["text_tokens"].to(device)
    text_masks = batch["text_masks"].to(device)
    image_masks = batch["image_masks"].to(device)
    modality_positions = batch["modality_positions"].to(device)
    pixel_values = batch["images"].to(device).to(dtype)

    clean = _encode_latents(vae_model, pixel_values)      # x1 (clean latent) [B,16,h,w]
    # per-sample transport plan: xt = noised latent (model input), ut = velocity target
    t_list, xt_list, ut_list = [], [], []
    for i in range(clean.shape[0]):
        t, x0, x1 = transport.sample(clean[i][None], None)        # max_t0=None -> full noise schedule
        t, xt, ut = transport.path_sampler.plan(t, x0, x1)
        t_list.append(t); xt_list.append(xt); ut_list.append(ut)
    t = torch.stack(t_list, dim=0).squeeze(-1)            # [B]
    xt = torch.cat(xt_list, dim=0)                        # [B,16,h,w]
    ut = torch.cat(ut_list, dim=0)                        # [B,16,h,w]  (velocity target)

    L = text_tokens.size(1)
    block_mask = omni_attn_mask_naive(text_tokens.size(0), L, modality_positions, device).to(dtype)
    return dict(
        text_tokens=text_tokens,
        image_latents=xt,
        t=t.to(dtype),
        attention_mask=block_mask,
        text_masks=text_masks,
        image_masks=image_masks,
        text_labels=None,                 # gen: no NTP loss
        image_labels=ut,                  # gen: flow (velocity MSE) loss
        modality_positions=modality_positions,
        output_hidden_states=True,
        max_seq_len=L,
        device=device,
    )


def build_und_kwargs(batch, model, vae_model, cfg):
    """UNDERSTANDING forward kwargs (image is condition).  t=1.0 => clean latent (und_max_t0=1.0)."""
    device, dtype = cfg.device, cfg.dtype
    text_tokens = batch["text_tokens"].to(device)
    text_labels = batch["text_labels"].to(device)
    text_masks = batch["text_masks"].to(device)
    image_masks = batch["image_masks"].to(device)
    modality_positions = batch["modality_positions"].to(device)
    pixel_values = batch["images"].to(device).to(dtype)

    clean = _encode_latents(vae_model, pixel_values)      # clean conditioning latent
    t = torch.full((clean.shape[0],), cfg.und_max_t0, device=device, dtype=dtype)  # 1.0

    L = text_tokens.size(1)
    block_mask = omni_attn_mask_naive(text_tokens.size(0), L, modality_positions, device).to(dtype)
    return dict(
        text_tokens=text_tokens,
        image_latents=clean,
        t=t,
        attention_mask=block_mask,
        text_masks=text_masks,
        image_masks=image_masks,
        text_labels=text_labels,          # und: NTP loss on answer tokens
        image_labels=None,                # und: no flow loss
        modality_positions=modality_positions,
        output_hidden_states=True,
        max_seq_len=L,
        device=device,
    )
