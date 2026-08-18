# Evaluate Janus-Pro-1B (base or LoRA-injected) on understanding + generation probes, writing
# per-concept JSON in the SAME schema as Harmon/inject/eval.py and Show-o/show-o2/inject/eval.py
# (so the shared aggregator can consume it):
#   {"understanding": {name: {existence_bacc, naming_4way, open_naming}},
#    "generation":    {name: {top1_hit_rate, mean_sim_correct, chance}}}
#
# Understanding = image->text via language_model.generate greedy, adapted from inference.py:36-67.
#   Metric logic (existence / 4-way naming / open naming) is copied VERBATIM from Harmon eval.
# Generation = text->image via 576-step autoregressive VQ sampling with CFG (cfg_weight=5),
#   gen_head + gen_vision_model.decode_code, adapted from generation_inference.py:54-109, scored
#   by DINOv2 top-1 retrieval over a concept bank (Dino class reused verbatim from Harmon eval).
#
#   python inject/eval.py --sides und gen --names ... --bank_names ... \
#       --lora_dir ckpt/janus_g0_gen --out results.json --gpu 0 --n_gen 8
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
from inject.loader import build_janus, load_lora, NUM_IMAGE_TOKENS, GRID, VQ_EMBED_DIM  # noqa: E402
from inject.data import CONCEPTS                                                        # noqa: E402
from janus.utils.io import load_pil_images                                             # noqa: E402

DINO = os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base")


def held_images(name, k=0):
    imgs = sorted(glob.glob(os.path.join(CONCEPTS, name, "held", "*.png")))
    return imgs[:k] if k else imgs


# ---------------- understanding (image -> text) ----------------
class JanusUnd:
    """Greedy VQA over (image, question) — mirrors inference.py:36-67 exactly."""

    def __init__(self, model, processor, tokenizer):
        self.m = model
        self.proc = processor
        self.tok = tokenizer
        self.dtype = next(model.parameters()).dtype
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def answer(self, img_path, question, max_new=32):
        m = self.m
        conversation = [
            {"role": "User", "content": self.proc.image_tag + "\n" + question,
             "images": [img_path]},
            {"role": "Assistant", "content": ""},
        ]
        pil_images = load_pil_images(conversation)
        prepare_inputs = self.proc(
            conversations=conversation, images=pil_images, force_batchify=True
        ).to(self.device, dtype=self.dtype)
        inputs_embeds = m.prepare_inputs_embeds(**prepare_inputs)
        outputs = m.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=self.tok.eos_token_id,
            bos_token_id=self.tok.bos_token_id,
            eos_token_id=self.tok.eos_token_id,
            max_new_tokens=max_new, do_sample=False, use_cache=True)
        return self.tok.decode(outputs[0].cpu().tolist(), skip_special_tokens=True).strip()


def yes_prob(ans):
    a = ans.lower()
    return a.startswith("yes") or ("yes" in a[:8] and "no" not in a[:8])


def eval_understanding(ev, names, bank_names, seed=0, max_imgs=6):
    # ---- metric logic copied VERBATIM from Harmon/inject/eval.py ----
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


class JanusGen:
    """text -> image via 576-step autoregressive VQ sampling + CFG (generation_inference.py:54-109).

    Returns ONE 384px PIL image per call (parallel_size=1, plus its CFG-uncond twin), so the
    Harmon-style eval_generation loop below stays verbatim.
    """

    def __init__(self, model, processor, tokenizer):
        self.m = model
        self.proc = processor
        self.tok = tokenizer
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def generate(self, prompt_text, temperature=1.0, cfg_weight=5.0):
        m, P = self.m, self.proc
        conversation = [{"role": "User", "content": prompt_text},
                        {"role": "Assistant", "content": ""}]
        sft = P.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation, sft_format=P.sft_format, system_prompt="")
        prompt = sft + P.image_start_tag                       # append <begin_of_image>
        input_ids = torch.LongTensor(self.tok.encode(prompt)).to(self.device)

        ps, T = 1, NUM_IMAGE_TOKENS                            # one image, 576 VQ steps
        tokens = input_ids[None].repeat(ps * 2, 1).clone()     # [2, L]  even=cond, odd=uncond
        tokens[1::2, 1:-1] = P.pad_id                          # uncond: keep only bos & boi
        inputs_embeds = m.language_model.get_input_embeddings()(tokens)  # [2, L, 2048]

        generated = torch.zeros((ps, T), dtype=torch.int, device=self.device)
        past = None
        for i in range(T):
            out = m.language_model.model(inputs_embeds=inputs_embeds, use_cache=True,
                                         past_key_values=past)
            past = out.past_key_values
            logits = m.gen_head(out.last_hidden_state[:, -1, :])   # [2, 16384]
            lc, lu = logits[0::2, :], logits[1::2, :]
            logits = lu + cfg_weight * (lc - lu)                   # classifier-free guidance
            probs = torch.softmax(logits / temperature, dim=-1)
            nt = torch.multinomial(probs, num_samples=1)           # [ps,1]
            generated[:, i] = nt.squeeze(-1)
            nt = torch.cat([nt, nt], dim=1).view(-1)               # duplicate for cond+uncond
            inputs_embeds = m.prepare_gen_img_embeds(nt).unsqueeze(1)   # [2,1,2048]

        dec = m.gen_vision_model.decode_code(
            generated.to(torch.int), shape=[ps, VQ_EMBED_DIM, GRID, GRID])   # [ps,3,384,384] in [-1,1]
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(dec[0])


def eval_generation(gen, names, bank_names, dino, n_gen=8, seed=0):
    # ---- metric logic copied VERBATIM from Harmon/inject/eval.py ----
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

    model, processor, tok = build_janus(device=dev)
    if args.lora_dir:
        load_lora(model, args.lora_dir)
    model.eval()

    res = {"lora_dir": args.lora_dir, "names": args.names, "sides": args.sides,
           "understanding": {}, "generation": {}}
    if "und" in args.sides:
        print("[janus-eval] understanding ...", flush=True)
        ev = JanusUnd(model, processor, tok)
        res["understanding"] = eval_understanding(ev, args.names, bank, args.seed)
    if "gen" in args.sides:
        print("[janus-eval] generation ...", flush=True)
        gen = JanusGen(model, processor, tok)
        dino = Dino(device=dev)
        res["generation"] = eval_generation(gen, args.names, bank, dino, args.n_gen, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[janus-eval] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
