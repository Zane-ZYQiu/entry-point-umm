# Entry-point sweep on Lumina-DiMOO, with no training at all.
#
# The backbone disconfounder. Across the first five hosts the patch works on BAGEL (Qwen2.5-7B) and
# Janus (Llama, 1.5B) and is inert on Show-o2 and Harmon (both Qwen2.5-1.5B-Instruct). Since BAGEL
# succeeds on a Qwen2.5 stack and Janus succeeds at 1.5B, neither the family nor the scale separates
# the two groups -- what the failures share is one specific instruction-tuned checkpoint, confounded
# with everything else about those two models. Omni-Diffusion varies the generation paradigm while
# holding the backbone near BAGEL's (Dream-7B is Qwen2.5-7B-initialised). Lumina-DiMOO varies the
# backbone itself: LLaDA-8B is trained from scratch as a diffusion language model, so it is the only
# host here whose weights never passed through a Qwen or Llama initialisation, and at 32 blocks /
# d_model 4096 it is also the deepest and widest stack in the set.
#
# Generation is fully discrete diffusion: MaskGit-style parallel unmasking of VQ tokens that live in
# the same vocabulary as text, so -- as with Janus and Omni-Diffusion -- a concept's visual address
# is simply the hidden state at its image-token positions. Bidirectional attention means every
# unmasking step re-runs the whole sequence, so the injector's hooks fire many times per image.
#
#   python inject/entry_patch.py --names ... --layer 4 --out r.json --gpu 0
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from config import SPECIAL_TOKENS                                        # noqa: E402
from model import LLaDAForMultiModalGeneration                           # noqa: E402
from generators.image_generation_generator import generate_image         # noqa: E402
from utils.image_utils import (add_break_line, calculate_vq_params,      # noqa: E402
                               decode_vq_to_image, encode_img_with_breaks)
from utils.prompt_utils import (generate_text_to_image_prompt,           # noqa: E402
                                generate_multimodal_understanding_prompt)

CONCEPTS = os.path.join(os.environ.get("UMM_REPO", ".."), "data/concepts_real")
DINO = os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base")
MODEL = os.path.join(os.environ.get("UMM_MODELS", "models"), "Lumina-DiMOO")

MASK = SPECIAL_TOKENS["mask_token"]
NEW_LINE = SPECIAL_TOKENS["newline_token"]
BOA = SPECIAL_TOKENS["answer_start"]
EOA = SPECIAL_TOKENS["answer_end"]
BOI = SPECIAL_TOKENS["boi"]
EOI = SPECIAL_TOKENS["eoi"]

TEMPLATES = ["{name}", "a {name}", "a photo of a {name}", "an image of a {name}",
             "this is a {name}", "a picture of a {name}"]
EMBED_LAYER = -2
FINAL_LAYER = -1
GEN_PX = 512          # 512x512 keeps the VQ grid at 32x32 = 1024 tokens and the sweep affordable


def held_images(name, k=0):
    ps = sorted(glob.glob(os.path.join(CONCEPTS, name, "held", "*.png")))
    return ps[:k] if k else ps


class Dino:
    def __init__(self, device="cuda:0"):
        from transformers import AutoImageProcessor, AutoModel
        self.p = AutoImageProcessor.from_pretrained(DINO)
        self.m = AutoModel.from_pretrained(DINO).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, pil):
        x = self.p(images=pil, return_tensors="pt").to(self.device)
        h = self.m(**x).last_hidden_state[:, 0]
        return F.normalize(h, dim=-1)[0].float().cpu()


# ---------------------------------------------------------------- the injector
class LuminaPatch:
    """One D-vector per concept, added to the shared stack's residual stream at one site.

    LLaDA keeps its blocks in `model.model.transformer.blocks` and passes the stream positionally,
    so the same fingerprint design as every other host applies unchanged: match the name's sub-word
    embeddings at block 0, then add the delta at block L.
    """

    def __init__(self, model, tokenizer, names, layer, device, n_probe=32, seed=0):
        self.model, self.layer, self.names = model, layer, list(names)
        self.blocks = model.model.transformer.blocks
        emb = model.model.transformer.wte
        hidden = emb.weight.shape[1]
        self.n_layers = len(self.blocks)
        self.delta = torch.zeros(len(names), hidden, device=device, dtype=torch.float32)

        pats = {}
        for k, name in enumerate(self.names):
            for variant in (" " + name, name):
                ids = tuple(tokenizer(variant)["input_ids"])
                if ids and ids not in pats:
                    pats[ids] = k
        self.patterns = [(k, list(ids)) for ids, k in pats.items()]
        assert self.patterns, "no name token patterns"

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.probe = torch.randperm(hidden, generator=g)[:n_probe].to(device)
        W = emb.weight
        self.first_fp = torch.stack([W[ids[0]][self.probe] for _, ids in self.patterns]).detach()
        self.rows = [W[torch.tensor(ids, device=device)].detach().clone()
                     for _, ids in self.patterns]

        self._hits = None
        self.n_locate, self.n_apply = 0, 0
        self._handles = [self.blocks[0].register_forward_pre_hook(self._locate, with_kwargs=True)]
        if layer != EMBED_LAYER:
            tgt = self.blocks[self.n_layers - 1] if layer == FINAL_LAYER else self.blocks[layer]
            self._handles.append(tgt.register_forward_hook(self._apply))

    def _stream(self, args, kwargs):
        if "x" in kwargs:
            return "x", kwargs["x"]
        return None, (args[0] if args else None)

    def _locate(self, module, args, kwargs):
        key, seq = self._stream(args, kwargs)
        self._hits = None
        if seq is None or not torch.is_tensor(seq) or seq.dim() != 3:
            return None
        with torch.no_grad():
            hit = (seq[:, :, self.probe].unsqueeze(2)
                   == self.first_fp.view(1, 1, -1, len(self.probe)).to(seq.dtype)).all(-1)
            found = hit.nonzero(as_tuple=False)
        hits = []
        B, T, _ = seq.shape
        with torch.no_grad():
            for b, t, p in found.tolist():
                k, ids = self.patterns[p]
                m = len(ids)
                if t + m > T:
                    continue
                if not torch.equal(seq[b, t:t + m], self.rows[p].to(seq.dtype)):
                    continue
                hits.append((b, t, k, m))
        if not hits:
            return None
        self._hits = hits
        self.n_locate += 1
        if self.layer == EMBED_LAYER:
            new = self._add(seq)
            if key is not None:
                kwargs[key] = new
                return args, kwargs
            return (new,) + tuple(args[1:]), kwargs
        return None

    def _add(self, x):
        out = x.clone()
        for b, t, k, m in self._hits:
            out[b, t:t + m] = out[b, t:t + m] + self.delta[k].to(x.dtype)
        self.n_apply += 1
        return out

    def _apply(self, module, args, output):
        if self._hits is None:
            return None
        if torch.is_tensor(output):
            return self._add(output)
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return (self._add(output[0]),) + tuple(output[1:])
        return None

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


# ---------------------------------------------------------------- reading the two sides
def _capture(model, blocks, layer, run):
    """Run `run()` and return block `layer`'s output.

    LLaDA's forward does expose output_hidden_states, but reading the site through the same hook
    mechanism the injector uses guarantees the address is taken from exactly the tensor the patch
    would modify, rather than from a parallel bookkeeping list.
    """
    store = {}
    if layer == EMBED_LAYER:
        tgt, want_input = blocks[0], True
    else:
        tgt = blocks[len(blocks) - 1] if layer == FINAL_LAYER else blocks[layer]
        want_input = False

    if want_input:
        def hook(mod, args, kwargs):
            store["h"] = (kwargs["x"] if "x" in kwargs else args[0]).detach()
            return None
        h = tgt.register_forward_pre_hook(hook, with_kwargs=True)
    else:
        def hook(mod, args, output):
            store["h"] = (output[0] if isinstance(output, tuple) else output).detach()
            return None
        h = tgt.register_forward_hook(hook)
    try:
        run()
    finally:
        h.remove()
    assert "h" in store, "capture hook never fired"
    return store["h"]


@torch.no_grad()
def image_address(model, tokenizer, vqvae, name, layer, device, n_img=8, pool="mean"):
    """Mean-pooled hidden state over the image-token positions, across n_img held-out views."""
    from utils.image_utils import var_center_crop, generate_crop_size_list
    blocks = model.model.transformer.blocks
    vae_scale = 2 ** (len(vqvae.config.block_out_channels) - 1)
    pooled = []
    for p in held_images(name, n_img):
        img = Image.open(p).convert("RGB")
        crop_sizes = generate_crop_size_list((GEN_PX // 32) ** 2, 32)
        img = var_center_crop(img, crop_size_list=crop_sizes)
        w, h = img.size
        seq_len, newline_every, gh, gw = calculate_vq_params(h, w, vae_scale)
        img_tok = encode_img_with_breaks(img, vqvae=vqvae)
        img_tok = add_break_line(img_tok, gh, gw, new_number=NEW_LINE)

        prompt = generate_multimodal_understanding_prompt("Describe this object.")
        ids = tokenizer(prompt)["input_ids"]
        seq = ids[:-1] + img_tok + ids[-1:]
        ids_t = torch.tensor([seq], device=device)

        # image positions are the VQ codes we just inserted, minus the row-break tokens
        lo, hi = len(ids) - 1, len(ids) - 1 + len(img_tok)
        mask = torch.zeros(len(seq), dtype=torch.bool)
        mask[lo:hi] = True
        mask &= (ids_t[0].cpu() != NEW_LINE)

        h = _capture(model, blocks, layer,
                     lambda: model(input_ids=ids_t, infer=True))
        if pool == "mean":           # the paper's address, unchanged
            pooled.append(h[0][mask.to(h.device)].float().mean(0))
        elif pool == "post":         # the token after the image span
            pooled.append(h[0][hi].float())
        else:
            # spatial readouts need the code grid: VQ codes (id >= 126356) in raster order, complete
            # rows only (upstream's second add_break_line truncates the last row)
            codes = (ids_t[0] >= 126356).nonzero().squeeze(-1)
            rows = codes.numel() // gw
            idx = codes[:rows * gw].to(h.device)
            pooled.append(_readout(h[0], idx, (rows, gw), p, pool))
    return torch.stack(pooled).mean(0)


def _readout(h, idx, grid, path, pool):
    """Alternative readouts of the image positions (second review): `idx` are the image positions
    in raster order over `grid`. mean = the paper's address."""
    x = h[idx].float()
    if pool == "mean":
        return x.mean(0)
    if pool == "max":
        return x.max(0).values
    if pool == "post":
        return h[idx[-1] + 1].float()
    gh, gw = grid
    if pool == "center":
        G = x.view(gh, gw, -1)
        return G[gh // 4:gh - gh // 4, gw // 4:gw - gw // 4].mean((0, 1))
    if pool == "fg":
        sys.path.insert(0, os.environ.get("UMM_REPO", ".."))
        from src.eval.address_probe_hosts import fg_mask
        return x[fg_mask(path, gh, gw).to(x.device)].mean(0)
    raise ValueError(pool)


@torch.no_grad()
def name_state(model, tokenizer, name, layer, device):
    """Mean-pooled hidden state over the name's own sub-word positions, averaged over templates."""
    blocks = model.model.transformer.blocks
    pooled = []
    for t in TEMPLATES:
        text = t.format(name=name)
        ids = tokenizer(text)["input_ids"]
        want = tokenizer(" " + name)["input_ids"]
        if text.startswith(name):
            want = tokenizer(name)["input_ids"]
        pos = None
        for s in range(len(ids) - len(want) + 1):
            if ids[s:s + len(want)] == want:
                pos = list(range(s, s + len(want)))
        if pos is None:
            continue
        ids_t = torch.tensor([ids], device=device)
        h = _capture(model, blocks, layer,
                     lambda: model(input_ids=ids_t, infer=True))
        pooled.append(h[0][pos].float().mean(0))
    return torch.stack(pooled).mean(0)


def closed_form(t, v, shuffle_seed=None):
    """Keep each name's own mean and deviation norm; rotate the deviation onto the target."""
    if shuffle_seed is not None:
        g = torch.Generator().manual_seed(shuffle_seed)
        perm = torch.randperm(v.shape[0], generator=g)
        while (perm == torch.arange(v.shape[0])).any():
            perm = torch.randperm(v.shape[0], generator=g)
        v = v[perm.to(v.device)]
    tc = t - t.mean(0, keepdim=True)
    vc = v - v.mean(0, keepdim=True)
    tgt = t.mean(0, keepdim=True) + tc.norm(dim=-1, keepdim=True) * F.normalize(vc, dim=-1)
    return tgt - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--bank_names", nargs="+", default=None)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--shuffle", action="store_true", help="derangement placebo")
    ap.add_argument("--word_target", nargs="+", default=None,
                    help="positive control: rotate onto a real word's state, same code path")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--pool", default="mean", choices=["mean", "max", "center", "fg", "post"],
                    help="readout of the image positions that defines the address")
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--n_addr_imgs", type=int, default=8)
    ap.add_argument("--timesteps", type=int, default=32)
    ap.add_argument("--cfg_scale", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda:0"
    from transformers import AutoTokenizer
    from diffusers import VQModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = LLaDAForMultiModalGeneration.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16).to(device).eval()
    vqvae = VQModel.from_pretrained(MODEL, subfolder="vqvae").to(device)
    bank = args.bank_names or args.names

    print(f"[patch] reading addresses at layer {args.layer} ...", flush=True)
    if args.word_target:
        assert len(args.word_target) == len(args.names), "one target word per name"
        v = torch.stack([name_state(model, tokenizer, w, args.layer, device)
                         for w in args.word_target])
    else:
        v = torch.stack([image_address(model, tokenizer, vqvae, n, args.layer, device,
                                       args.n_addr_imgs, pool=args.pool) for n in args.names])
    t = torch.stack([name_state(model, tokenizer, n, args.layer, device) for n in args.names])
    delta = closed_form(t, v, shuffle_seed=0 if args.shuffle else None) * args.alpha
    rel = (delta.norm(dim=-1) / t.norm(dim=-1)).mean().item()
    tc = (t + delta) - (t + delta).mean(0, keepdim=True)
    vc = v - v.mean(0, keepdim=True)
    cos = F.cosine_similarity(tc, vc, dim=-1).mean().item()
    print(f"[patch] |delta|/|state| = {rel:.3f}   centred cos = {cos:.4f}", flush=True)

    patch = LuminaPatch(model, tokenizer, args.names, args.layer, device)
    patch.delta.copy_(delta)

    dino = Dino(device=device)
    protos = {n: torch.stack([dino.embed(Image.open(p).convert("RGB"))
                              for p in held_images(n, 8)]).mean(0) for n in bank}
    names_b = list(protos.keys())
    P = torch.stack([protos[n] for n in names_b])

    vae_scale = 2 ** (len(vqvae.config.block_out_channels) - 1)
    seq_len, newline_every, gh, gw = calculate_vq_params(GEN_PX, GEN_PX, vae_scale)

    # Resume from a partial run. These sweeps take hours per site and are killed by things outside
    # their control (a cluster master finishing its own shard tears the pod down mid-generation).
    # Checkpointing per concept turns a kill from "lose the whole site" into "lose one concept".
    part_path = args.out + ".partial"
    per = {}
    if os.path.exists(part_path):
        try:
            per = json.load(open(part_path))
            if per:
                print(f"[patch] resuming, {len(per)} concepts already done", flush=True)
        except Exception:
            per = {}
    for name in args.names:
        if name in per:
            continue
        hits, sims = 0, []
        n0 = patch.n_apply
        for i in range(args.n_gen):
            torch.manual_seed(1000 + i)
            con, uncon = generate_text_to_image_prompt(f"a photo of a {name}")
            con_ids = tokenizer(con)["input_ids"]
            uncon_ids = tokenizer(uncon)["input_ids"]
            img_mask = add_break_line([MASK] * seq_len, gh, gw, new_number=NEW_LINE)
            prompt_ids = torch.tensor(
                [con_ids + [BOA] + [BOI] + img_mask + [EOI] + [EOA]], device=device)
            vq = generate_image(
                model, prompt_ids, seq_len=seq_len, newline_every=newline_every,
                timesteps=args.timesteps, temperature=1.0, cfg_scale=args.cfg_scale,
                uncon_ids=torch.tensor([uncon_ids], device=device),
                code_start=len(con_ids) + 2)
            # Use the repo's decoder, not a hand-rolled one: the generated codes are in the
            # model's TOKEN-ID space and must have the image-token offset subtracted before they
            # index the codebook. Passing raw ids trips a device-side assert, and any decode that
            # silently differed from upstream would corrupt every retrieval score.
            img = decode_vq_to_image(vq, "", vae_ckpt=MODEL,
                                     image_height=GEN_PX, image_width=GEN_PX, vqvae=vqvae)
            e = dino.embed(img)
            s = P @ e
            hits += int(names_b[int(s.argmax())] == name)
            sims.append(float(s[names_b.index(name)]))
        per[name] = {"top1_hit_rate": hits / args.n_gen,
                     "mean_sim_correct": float(np.mean(sims)) if sims else None,
                     "chance": 1.0 / len(names_b),
                     "n_apply": patch.n_apply - n0}
        print(f"  [gen] {name:12s} top1={per[name]['top1_hit_rate']:.3f} "
              f"applied={per[name]['n_apply']}", flush=True)
        json.dump(per, open(part_path, "w"))
        assert per[name]["n_apply"] > 0, (
            f"the patch never fired while generating for {name}: a floor score would mean nothing")

    out = {"arch": "lumina-dimoo-8b", "n_layers": patch.n_layers, "layer": args.layer,
           "shuffle": args.shuffle, "alpha": args.alpha, "word_target": args.word_target,
           "pool": args.pool,
           "delta_rel_norm": rel, "centred_cos": cos,
           "names": args.names, "bank": names_b, "generation": per,
           "n_locate": patch.n_locate, "n_apply": patch.n_apply,
           "mean_top1": float(np.mean([r["top1_hit_rate"] for r in per.values()]))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f"[patch] layer {args.layer}: mean top1 = {out['mean_top1']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
