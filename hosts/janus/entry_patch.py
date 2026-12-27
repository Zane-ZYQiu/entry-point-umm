# Entry-point sweep on a SECOND architecture, with no training at all.
#
# The paper's central claim -- that an injected binding is usable only if it enters early enough
# into computation both tasks run -- was measured on BAGEL (28 layers, Mixture-of-Transformers,
# rectified-flow generation). Janus-Pro-1B is a different animal on every axis that could matter:
# 24 layers, a stock LlamaForCausalLM shared by both directions, decoupled encoders (SigLIP for
# understanding, LlamaGen-VQ for generation), and autoregressive discrete generation instead of
# continuous flow. If the window is a fact about deep stacks it should reappear here at a similar
# RELATIVE depth; if it was a fact about BAGEL, it should not.
#
# The intervention is the closed-form activation patch, which needs no optimiser and therefore no
# port of the training stack:
#
#   1. address v -- run the concept's held-out images through the understanding pathway and mean-
#      pool the shared LLM's hidden state at layer L over the 576 image positions;
#   2. name state t -- run the name in short context-free templates and mean-pool over its own
#      sub-word positions at the same layer;
#   3. rotate -- keep t's own mean and deviation norm, turn only the deviation direction onto v's.
#      This is the minimal edit satisfying a centred-cosine alignment: it transfers WHICH concept
#      the state points at without transferring the modality offset or the magnitude, which is what
#      broke the naive v - t version on BAGEL;
#   4. inject -- add the resulting delta to the residual stream at layer L wherever the name's
#      sub-word tokens sit, and generate. Positions are recovered by fingerprinting the incoming
#      embeddings at layer 0, so the same object works for the text pass and the generation pass
#      without either of them knowing about it.
#
# Every weight stays frozen. Only the layer index changes across the sweep.
#
#   python inject/entry_patch.py --names ... --bank_names ... --layer 3 --out results.json --gpu 0
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from inject.loader import build_janus                      # noqa: E402
from inject.data import CONCEPTS                           # noqa: E402
from inject.eval import Dino, JanusGen, held_images        # noqa: E402
from janus.utils.io import load_pil_images                 # noqa: E402

TEMPLATES = ["{name}", "a {name}", "a photo of a {name}", "an image of a {name}",
             "this is a {name}", "a picture of a {name}"]
EMBED_LAYER = -2      # patch the input embeddings (the textual-inversion endpoint)
FINAL_LAYER = -1      # patch the last block's output (the readout endpoint)


# ---------------------------------------------------------------- the injector
class JanusPatch:
    """One D-vector per concept, added to the residual stream at one site.

    Plain object, not an nn.Module: it holds the model it hooks, and registering that as a
    submodule would make `model.to(...)` recurse.
    """

    def __init__(self, model, tokenizer, names, layer, device, n_probe=32, seed=0):
        self.model, self.layer, self.names = model, layer, list(names)
        lm = model.language_model.model
        hidden = lm.config.hidden_size
        self.n_layers = len(lm.layers)
        self.delta = torch.zeros(len(names), hidden, device=device, dtype=torch.float32)

        emb = model.language_model.get_input_embeddings().weight
        pats = {}
        for k, name in enumerate(self.names):
            for variant in (" " + name, name):
                ids = tuple(tokenizer.encode(variant, add_special_tokens=False))
                if ids and ids not in pats:
                    pats[ids] = k
        self.patterns = [(k, list(ids)) for ids, k in pats.items()]
        assert self.patterns, "no name token patterns"

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.probe = torch.randperm(hidden, generator=g)[:n_probe].to(device)
        self.first_fp = torch.stack([emb[ids[0]][self.probe] for _, ids in self.patterns]).detach()
        self.rows = [emb[torch.tensor(ids, device=device)].detach().clone()
                     for _, ids in self.patterns]

        self._hits = None           # list of (batch, start, concept_idx, length)
        self._handles = [lm.layers[0].register_forward_pre_hook(self._locate, with_kwargs=True)]
        if layer == EMBED_LAYER:
            pass                                        # _locate applies it in place
        else:
            tgt = lm.layers[self.n_layers - 1] if layer == FINAL_LAYER else lm.layers[layer]
            self._handles.append(tgt.register_forward_hook(self._apply))

    # -- hooks ---------------------------------------------------------------------------------
    def _stream(self, args, kwargs):
        if "hidden_states" in kwargs:
            return "hidden_states", kwargs["hidden_states"]
        return None, (args[0] if args else None)

    def _locate(self, module, args, kwargs):
        key, seq = self._stream(args, kwargs)
        self._hits = None
        if seq is None or seq.dim() != 3:
            return None
        with torch.no_grad():
            hit = (seq[:, :, self.probe].unsqueeze(2)
                   == self.first_fp.view(1, 1, -1, len(self.probe)).to(seq.dtype)).all(-1)
            found = hit.nonzero(as_tuple=False)          # [n, 3] = (batch, t, pattern)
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
def _layer_index(layer, n_layers):
    """hidden_states index for a site. hidden_states[0] is the embedding output."""
    if layer == EMBED_LAYER:
        return 0
    if layer == FINAL_LAYER:
        return n_layers
    return layer + 1


def vq_image_embeds(model, pi, dtype):
    """The SAME image through Janus's generation-side input path: LlamaGen VQ codes ->
    gen_embed -> gen_aligner (modeling_vlm.prepare_gen_img_embeds), i.e. a reconstruction code
    entering the same shared LLM at the same 576 positions the SigLIP tokens normally occupy."""
    pix = pi.pixel_values[:, 0].to(dtype)                    # [1,3,384,384] in [-1,1]
    _, _, info = model.gen_vision_model.encode(pix)
    ids = info[2].view(pix.shape[0], -1).long()              # [1,576], raster order
    return model.prepare_gen_img_embeds(ids).to(dtype)       # [1,576,D]


@torch.no_grad()
def image_inputs_embeds(model, pi, dtype, address_path="siglip"):
    emb = model.prepare_inputs_embeds(**pi).to(dtype)
    if address_path == "vq":
        emb[pi.images_seq_mask] = vq_image_embeds(model, pi, dtype)[0]
    return emb


@torch.no_grad()
def image_address(model, proc, name, layer, device, n_img=8, address_path="siglip"):
    """Mean-pooled hidden state over the image positions, across n_img held-out views."""
    n_layers = len(model.language_model.model.layers)
    idx = _layer_index(layer, n_layers)
    dtype = next(model.parameters()).dtype
    pooled = []
    for p in held_images(name, n_img):
        conv = [{"role": "User", "content": proc.image_tag + "\nDescribe this object.",
                 "images": [p]},
                {"role": "Assistant", "content": ""}]
        pi = proc(conversations=conv, images=load_pil_images(conv), force_batchify=True).to(device)
        emb = image_inputs_embeds(model, pi, dtype, address_path)
        out = model.language_model.model(inputs_embeds=emb, output_hidden_states=True,
                                         use_cache=False)
        h = out.hidden_states[idx][0]                       # [T, D]
        mask = pi.images_seq_mask[0].to(h.device)
        pooled.append(h[mask].float().mean(0))
    return torch.stack(pooled).mean(0)


@torch.no_grad()
def name_state(model, tok, name, layer, device):
    """Mean-pooled hidden state over the name's own sub-word positions, averaged over templates."""
    n_layers = len(model.language_model.model.layers)
    idx = _layer_index(layer, n_layers)
    embed = model.language_model.get_input_embeddings()
    dtype = next(model.parameters()).dtype
    pooled = []
    for t in TEMPLATES:
        text = t.format(name=name)
        ids = tok.encode(text)                              # keeps bos
        want = tok.encode(" " + name, add_special_tokens=False)
        if text.startswith(name):
            want = tok.encode(name, add_special_tokens=False)
        pos = None
        for s in range(len(ids) - len(want) + 1):
            if ids[s:s + len(want)] == want:
                pos = list(range(s, s + len(want)))
        if pos is None:
            continue
        x = embed(torch.tensor([ids], device=device)).to(dtype)
        out = model.language_model.model(inputs_embeds=x, output_hidden_states=True,
                                         use_cache=False)
        pooled.append(out.hidden_states[idx][0][pos].float().mean(0))
    return torch.stack(pooled).mean(0)


def closed_form(t, v, shuffle_seed=None):
    """Keep each name's own mean and deviation norm; rotate the deviation onto the image address.

    Transferring v - t directly moves the modality offset and the magnitude too, neither of which a
    centred-cosine objective asks for, and on BAGEL that broke the model outright. `shuffle_seed`
    builds the derangement placebo: every concept gets ANOTHER concept's address, same magnitude
    and direction statistics, wrong content.
    """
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
    ap.add_argument("--layer", type=int, required=True,
                    help="decoder layer whose output is patched; -2 = embeddings, -1 = last block")
    ap.add_argument("--shuffle", action="store_true", help="derangement placebo")
    ap.add_argument("--word_target", nargs="+", default=None,
                    help="POSITIVE CONTROL, one real English word per name: rotate each pseudo-name "
                         "onto a real WORD's state instead of onto a visual address, same code path. "
                         "Run here so the two hosts where visual addresses DO work have the same "
                         "text-to-text reference as the two where they do not; without it, a host "
                         "that fails on visual addresses cannot be distinguished from a host that "
                         "resists activation steering at that site generally.")
    ap.add_argument("--address_path", choices=["siglip", "vq"], default="siglip",
                    help="second review: read the visual address from the understanding (SigLIP) "
                         "input path or from the generation (VQ) input path of the SAME model")
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--n_addr_imgs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    model, proc, tok = build_janus(device=device)
    bank = args.bank_names or args.names

    print(f"[patch] reading addresses at layer {args.layer} ...", flush=True)
    if args.word_target:
        assert len(args.word_target) == len(args.names), "one target word per name"
        v = torch.stack([name_state(model, tok, w, args.layer, device) for w in args.word_target])
    else:
        v = torch.stack([image_address(model, proc, n, args.layer, device, args.n_addr_imgs,
                                       address_path=args.address_path) for n in args.names])
    t = torch.stack([name_state(model, tok, n, args.layer, device) for n in args.names])
    delta = closed_form(t, v, shuffle_seed=0 if args.shuffle else None)
    rel = (delta.norm(dim=-1) / t.norm(dim=-1)).mean().item()
    # the alignment the edit achieves, by construction: centred cosine of patched name to address
    tc = (t + delta) - (t + delta).mean(0, keepdim=True)
    vc = v - v.mean(0, keepdim=True)
    cos = F.cosine_similarity(tc, vc, dim=-1).mean().item()
    print(f"[patch] |delta|/|state| = {rel:.3f}   centred cos(patched name, address) = {cos:.4f}",
          flush=True)

    patch = JanusPatch(model, tok, args.names, args.layer, device)
    patch.delta.copy_(delta)

    dino = Dino(device=device)
    gen = JanusGen(model, proc, tok)
    protos = {n: torch.stack([dino.embed(Image.open(p).convert("RGB"))
                              for p in held_images(n, 8)]).mean(0) for n in bank}
    names_b = list(protos.keys())
    P = torch.stack([protos[n] for n in names_b])

    per = {}
    for name in args.names:
        hits, sims = 0, []
        for i in range(args.n_gen):
            torch.manual_seed(1000 + i)
            img = gen.generate(f"a photo of a {name}")
            e = dino.embed(img)
            s = P @ e
            hits += int(names_b[int(s.argmax())] == name)
            sims.append(float(s[names_b.index(name)]))
        per[name] = {"top1_hit_rate": hits / args.n_gen,
                     "mean_sim_correct": float(np.mean(sims)),
                     "chance": 1.0 / len(names_b)}
        print(f"  [gen] {name:12s} top1={per[name]['top1_hit_rate']:.3f} "
              f"sim={per[name]['mean_sim_correct']:.3f}", flush=True)

    out = {"arch": "janus-pro-1b", "n_layers": patch.n_layers, "layer": args.layer,
           "shuffle": args.shuffle, "word_target": args.word_target,
           "address_path": args.address_path,
           "delta_rel_norm": rel, "centred_cos": cos,
           "names": args.names, "bank": names_b, "generation": per,
           "mean_top1": float(np.mean([r["top1_hit_rate"] for r in per.values()]))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[patch] layer {args.layer}: mean top1 = {out['mean_top1']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
