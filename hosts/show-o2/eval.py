# Evaluate Show-o2 (base or LoRA-injected) on understanding + generation probes, writing
# per-concept JSON in the SAME schema as Harmon/inject/eval.py (so the shared aggregator can
# consume it):
#   {"understanding": {name: {existence_bacc, naming_4way, open_naming}},
#    "generation":    {name: {top1_hit_rate, mean_sim_correct, chance}}}
#
# Understanding = image->text via model.mmu_generate (greedy, top_k=1), adapted from
#   inference_mmu.py:105-169.  Metric logic (existence / 4-way naming / open naming) is copied
#   verbatim from Harmon/inject/eval.py.
# Generation = text->image via the transport Sampler + model.t2i_generate + WanVAE decode,
#   adapted from inference_t2i.py:117-199, scored by DINOv2 top-1 retrieval over a concept bank.
#
#   python inject/eval.py --sides und gen --names ... --bank_names ... \
#       --lora_dir ckpt/showo2_g0_gen --out results.json --gpu 0 --n_gen 8
import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from inject.loader import build_showo2, load_lora            # noqa: E402
from inject.data import CONCEPTS                              # noqa: E402
from datasets.utils import image_transform                   # noqa: E402
from models import omni_attn_mask_naive                      # noqa: E402
from models.misc import prepare_gen_input                    # noqa: E402
from transport import Sampler, create_transport              # noqa: E402

DINO = os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base")


def denorm(images):
    """[-1,1] float CHW tensor batch -> uint8 [B,H,W,3] numpy (copy of utils.denorm)."""
    images = torch.clamp((images + 1.0) / 2.0, min=0.0, max=1.0).to(torch.float32)
    images *= 255.0
    return images.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)


def held_images(name, k=0):
    imgs = sorted(glob.glob(os.path.join(CONCEPTS, name, "held", "*.png")))
    return imgs[:k] if k else imgs


# ---------------- understanding (image -> text) ----------------
class Showo2Und:
    """Greedy VQA over (image, question) — mirrors inference_mmu.py exactly."""

    def __init__(self, model, vae_model, tok, cfg):
        self.m = model
        self.vae = vae_model
        self.tok = tok
        self.cfg = cfg
        self.dtype = next(model.parameters()).dtype
        self.device = cfg.device
        # chat scaffold pieces (inference_mmu.py:100-103)
        self.sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>",
                           add_special_tokens=False).input_ids
        self.role_a = tok("\n<|im_start|>user\n", add_special_tokens=False).input_ids
        self.role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False).input_ids

    @torch.no_grad()
    def answer(self, img_path, question, max_new=32):
        m, cfg = self.m, self.cfg
        # encode image -> fused image embeds (dual path), exactly like inference_mmu.py:112-121
        image = image_transform(Image.open(img_path).convert("RGB"),
                                resolution=cfg.resolution)[None].to(self.device)
        image_latents = self.vae.sample(image.unsqueeze(2)).squeeze(2).to(self.dtype)
        und = m.image_embedder_und(image_latents)
        gen = m.image_embedder_gen(image_latents)
        und = und + m.position_embedding(m.image_position_ids)
        und = m.und_trans(und)["last_hidden_state"]
        image_embeds = m.fusion_proj(torch.cat([und, gen], dim=-1))

        q_ids = self.tok(question, add_special_tokens=False).input_ids
        tta = torch.tensor([cfg.bos_id] + self.sys_ids + self.role_a, device=self.device)[None]
        ttb = torch.tensor([cfg.boi_id, cfg.eoi_id] + q_ids + self.role_b, device=self.device)[None]
        ea = m.showo.model.embed_tokens(tta)
        eb = m.showo.model.embed_tokens(ttb)

        # time embed prepended to the image span (add_time_embeds=True)
        time_embeds = m.time_embed(torch.tensor([[1.0]], device=self.device), ea.dtype)
        if hasattr(m, "time_embed_proj"):
            time_embeds = m.time_embed_proj(time_embeds)
        input_embeds = torch.cat(
            [ea, eb[:, :1], time_embeds, image_embeds, eb[:, 1:]], dim=1).to(self.dtype)
        modality_positions = torch.tensor(
            [tta.shape[1] + 2, cfg.num_mmu_image_tokens], device=self.device)[None, None, :]
        attn = omni_attn_mask_naive(
            input_embeds.size(0), input_embeds.size(1), modality_positions,
            self.device, inverted=True).to(self.dtype)

        out = m.mmu_generate(input_embeds=input_embeds, attention_mask=attn, top_k=1,
                             max_new_tokens=max_new, eos_token=self.tok.eos_token_id)
        if len(out) == 0:
            return ""
        toks = torch.stack(out)[None]
        return self.tok.batch_decode(toks, skip_special_tokens=True)[0].strip()


def yes_prob(ans):
    a = ans.lower()
    return a.startswith("yes") or ("yes" in a[:8] and "no" not in a[:8])


def eval_understanding(ev, names, bank_names, seed=0, max_imgs=6):
    # ---- metric logic copied verbatim from Harmon/inject/eval.py ----
    rng = random.Random(seed)
    imgs = {n: held_images(n, max_imgs) for n in sorted(set(names) | set(bank_names))}
    out = {}
    for name in names:
        pos = imgs.get(name, [])
        if not pos:
            continue
        # existence: balanced accuracy over pos (yes) and neg (no) images
        neg_pool = [p for n2 in bank_names if n2 != name for p in imgs.get(n2, [])]
        negs = rng.sample(neg_pool, min(len(pos), len(neg_pool)))
        tp = sum(yes_prob(ev.answer(p, f"Is there a {name} in this image? Answer yes or no."))
                 for p in pos) / max(1, len(pos))
        tn = sum(not yes_prob(ev.answer(p, f"Is there a {name} in this image? Answer yes or no."))
                 for p in negs) / max(1, len(negs))
        existence = 0.5 * (tp + tn)
        # 4-way naming (letter MCQ)
        hits = 0
        for p in pos:
            distr = rng.sample([n for n in bank_names if n != name], 3)
            opts = distr + [name]; rng.shuffle(opts)
            letters = [chr(ord('A') + i) for i in range(4)]
            gold = letters[opts.index(name)]
            opt_str = " ".join(f"({l}) {o}" for l, o in zip(letters, opts))
            ans = ev.answer(p, f"What is the object in the image called? Choose one: {opt_str}. "
                               f"Answer with the letter only.", max_new=4)
            pred = next((c for c in ans.upper() if c in "ABCD"), None)
            hits += (pred == gold)
        naming = hits / max(1, len(pos))
        # open naming: does the free answer contain the pseudo-name?
        opens = sum(name.lower() in ev.answer(p, "What is this object called?", max_new=16).lower()
                    for p in pos) / max(1, len(pos))
        out[name] = {"existence_bacc": existence, "naming_4way": naming, "open_naming": opens}
        print(f"  [und] {name}: {out[name]}", flush=True)
    return out


# ---------------- generation (text -> image) ----------------
class Dino:
    def __init__(self, path=DINO, device="cuda:0"):
        from transformers import AutoModel, AutoImageProcessor
        self.proc = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, pil):
        inp = self.proc(images=pil, return_tensors="pt").to(self.device)
        out = self.model(**inp).last_hidden_state[:, 0]  # CLS
        return torch.nn.functional.normalize(out, dim=-1)[0].float().cpu()


class Showo2Gen:
    """text -> image via transport ODE + t2i_generate + WanVAE decode (inference_t2i.py)."""

    def __init__(self, model, vae_model, tok, cfg):
        self.m = model
        self.vae = vae_model
        self.tok = tok
        self.cfg = cfg
        self.dtype = next(model.parameters()).dtype
        self.device = cfg.device
        t = cfg.transport
        self.transport = create_transport(
            path_type=t["path_type"], prediction=t["prediction"], loss_weight=t["loss_weight"],
            train_eps=t["train_eps"], sample_eps=t["sample_eps"], snr_type=t["snr_type"],
            do_shift=t["do_shift"], seq_len=cfg.num_t2i_image_tokens)
        self.sampler = Sampler(self.transport)

    @torch.no_grad()
    def generate(self, prompt):
        m, cfg = self.m, self.cfg
        tt, tt_null, mp, mp_null = prepare_gen_input(
            [prompt], self.tok, cfg.num_t2i_image_tokens, cfg.bos_id, cfg.eos_id,
            cfg.boi_id, cfg.eoi_id, cfg.pad_id, cfg.img_pad_id, cfg.max_text_len, self.device)

        z = torch.randn((1, cfg.image_latent_dim,
                         cfg.latent_height * cfg.patch_size,
                         cfg.latent_width * cfg.patch_size)).to(torch.bfloat16).to(self.device)

        gs = cfg.guidance_scale
        if gs > 0:
            z = torch.cat([z, z], dim=0)
            text_tokens = torch.cat([tt, tt_null], dim=0)
            modality_positions = torch.cat([mp, mp_null], dim=0)
        else:
            text_tokens, modality_positions = tt, mp
        block_mask = omni_attn_mask_naive(
            text_tokens.size(0), cfg.max_seq_len, modality_positions, self.device).to(self.dtype)

        model_kwargs = dict(text_tokens=text_tokens, attention_mask=block_mask,
                            modality_positions=modality_positions, output_hidden_states=True,
                            max_seq_len=cfg.max_seq_len, guidance_scale=gs)
        tr = cfg.transport
        sample_fn = self.sampler.sample_ode(
            sampling_method=tr["sampling_method"], num_steps=cfg.num_inference_steps,
            atol=tr["atol"], rtol=tr["rtol"], reverse=tr["reverse"],
            time_shifting_factor=tr["time_shifting_factor"])
        samples = sample_fn(z, m.t2i_generate, **model_kwargs)[-1]
        samples = torch.chunk(samples, 2)[0] if gs > 0 else samples
        samples = samples.unsqueeze(2)                       # add T=1 dim for WanVAE
        images = self.vae.batch_decode(samples).squeeze(2)   # pixels in [-1,1]
        images = denorm(images)                              # uint8 [B,H,W,3]
        return Image.fromarray(images[0])


def eval_generation(gen, names, bank_names, dino, n_gen=8, seed=0):
    # ---- metric logic copied verbatim from Harmon/inject/eval.py ----
    protos = {}
    for n in bank_names:
        embs = [dino.embed(Image.open(p).convert("RGB")) for p in held_images(n, 8)]
        protos[n] = torch.stack(embs).mean(0)
    bank = list(protos.keys())
    P = torch.stack([protos[n] for n in bank])
    chance = 1.0 / len(bank)
    out = {}
    for name in names:
        hits, sims = 0, []
        for i in range(n_gen):
            img = gen.generate(f"a photo of a {name}")
            e = dino.embed(img)
            sim = P @ e
            top = bank[int(sim.argmax())]
            hits += (top == name)
            sims.append(float(sim[bank.index(name)]))
        out[name] = {"top1_hit_rate": hits / n_gen,
                     "mean_sim_correct": float(np.mean(sims)), "chance": chance}
        print(f"  [gen] {name}: top1={out[name]['top1_hit_rate']:.3f} "
              f"sim={out[name]['mean_sim_correct']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", nargs="+", default=["und", "gen"], choices=["und", "gen"])
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--bank_names", nargs="+", default=None)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bank = args.bank_names or args.names
    dev = f"cuda:{args.gpu}"

    model, vae_model, tok, cfg = build_showo2(device=dev)
    cfg.device = dev
    cfg.dtype = next(model.parameters()).dtype
    if args.lora_dir:
        load_lora(model, args.lora_dir)
    model.eval()

    res = {"lora_dir": args.lora_dir, "names": args.names, "sides": args.sides,
           "understanding": {}, "generation": {}}
    if "und" in args.sides:
        print("[showo2-eval] understanding ...", flush=True)
        ev = Showo2Und(model, vae_model, tok, cfg)
        res["understanding"] = eval_understanding(ev, args.names, bank, args.seed)
    if "gen" in args.sides:
        print("[showo2-eval] generation ...", flush=True)
        gen = Showo2Gen(model, vae_model, tok, cfg)
        dino = Dino(device=dev)
        res["generation"] = eval_generation(gen, args.names, bank, dino, args.n_gen, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[showo2-eval] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
