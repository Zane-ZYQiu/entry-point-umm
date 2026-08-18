# Entry-point sweep on Show-o2-1.5B, with no training at all.
#
# Third architecture for the depth claim. Show-o2 is the interesting one for a specific reason: it
# and Janus-Pro-1B have almost identical MEASURED parameter sharing (0.869 vs 0.873 on the backbone)
# and identical scale, yet the four-architecture study found very different cross-task transfer.
# If the entry-point window sits at the same relative depth in both, then the window is a fact about
# where a binding enters a deep stack and not a fact about how much of the stack the two tasks share.
#
# Show-o2 differs from both earlier hosts in what it does with the residual stream:
#   * one shared Qwen2.5-1.5B transformer (28 layers, hidden 1536) over interleaved text+image
#     tokens, with a DUAL-PATH image embedder (SigLIP semantic layers + a generation projector)
#     fused by `fusion_proj` before anything enters the LLM;
#   * generation is continuous flow matching read out of the LLM's last hidden state through a
#     10-layer diffusion head -- so unlike Janus there is no discrete image vocabulary, and unlike
#     BAGEL the generation expert is a head rather than a parallel set of blocks;
#   * every denoising step re-runs the whole stack, so the injector's hooks fire 50 times per image.
#
# The intervention is unchanged from the other hosts, which is the point -- read the concept's
# address off the understanding pathway at layer L, read the name's own state at the same layer,
# rotate the name's deviation onto the address keeping its own mean and norm, add the resulting
# delta wherever the name's sub-word tokens sit. Every weight stays frozen; only the layer moves.
#
#   python inject/entry_patch.py --names ... --layer 3 --out r.json --gpu 0
#
# Run with cwd = the show-o2 repo root so `models.` / `transport.` resolve.
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from datasets.utils import image_transform                    # noqa: E402
from models import omni_attn_mask_naive                       # noqa: E402
from inject.loader import build_showo2                        # noqa: E402
from inject.eval import Dino, Showo2Gen, held_images          # noqa: E402

TEMPLATES = ["{name}", "a {name}", "a photo of a {name}", "an image of a {name}",
             "this is a {name}", "a picture of a {name}"]
EMBED_LAYER = -2      # patch the input embeddings (the textual-inversion endpoint)
FINAL_LAYER = -1      # patch the last block's output (the readout endpoint)


# ---------------------------------------------------------------- the injector
class Showo2Patch:
    """One D-vector per concept, added to the shared stack's residual stream at one site.

    Plain object, not an nn.Module: it holds the model it hooks, and registering that as a
    submodule would make `model.to(...)` recurse.

    Name positions are recovered by fingerprinting the incoming embeddings at layer 0 rather than
    by tracking token indices, because the two directions build their sequences completely
    differently -- understanding concatenates [chat scaffold | boi | time | image | question],
    generation hands `prepare_gen_input` a padded 1024-slot sequence with the image span written
    over after embedding. Fingerprinting means neither pass has to know the injector exists.
    """

    def __init__(self, model, tokenizer, names, layer, device, n_probe=32, seed=0):
        self.model, self.layer, self.names = model, layer, list(names)
        lm = model.showo.model                       # shared Qwen2 stack
        hidden = lm.config.hidden_size
        self.n_layers = len(lm.layers)
        self.delta = torch.zeros(len(names), hidden, device=device, dtype=torch.float32)

        emb = lm.embed_tokens.weight
        pats = {}
        for k, name in enumerate(self.names):
            for variant in (" " + name, name):
                ids = tuple(tokenizer(variant, add_special_tokens=False).input_ids)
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
        # A patch that silently never fires is indistinguishable from a patch that fires and does
        # nothing, and the second is the result we are trying to measure. Both directions are
        # counted and written into the output so a floor reading can be checked against them.
        self.n_locate, self.n_apply = 0, 0
        self._handles = [lm.layers[0].register_forward_pre_hook(self._locate, with_kwargs=True)]
        if layer != EMBED_LAYER:    # for the embedding endpoint _locate applies it in place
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
def _layer_index(layer, n_layers):
    """hidden_states index for a site. hidden_states[0] is the embedding output."""
    if layer == EMBED_LAYER:
        return 0
    if layer == FINAL_LAYER:
        return n_layers
    return layer + 1


class UndReader:
    """Runs the understanding pathway and hands back the shared stack's hidden states.

    Rebuilt here rather than reused from `Showo2Und` because that class only exposes decoded text;
    we need the image span's hidden state at an arbitrary layer, and we need to know exactly which
    positions the image occupies. Sequence layout follows inference_mmu.py:
    [bos + system + user-role | boi | time-embed | 729 image tokens | question + assistant-role].
    """

    def __init__(self, model, vae_model, tok, cfg):
        self.m, self.vae, self.tok, self.cfg = model, vae_model, tok, cfg
        self.dtype = next(model.parameters()).dtype
        self.device = cfg.device
        self.sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>",
                           add_special_tokens=False).input_ids
        self.role_a = tok("\n<|im_start|>user\n", add_special_tokens=False).input_ids
        self.role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False).input_ids

    @torch.no_grad()
    def hidden(self, img_path, question, layer):
        m, cfg = self.m, self.cfg
        image = image_transform(Image.open(img_path).convert("RGB"),
                                resolution=cfg.resolution)[None].to(self.device)
        latents = self.vae.sample(image.unsqueeze(2)).squeeze(2).to(self.dtype)
        und = m.image_embedder_und(latents)
        gen = m.image_embedder_gen(latents)
        und = und + m.position_embedding(m.image_position_ids)
        und = m.und_trans(und)["last_hidden_state"]
        image_embeds = m.fusion_proj(torch.cat([und, gen], dim=-1))

        q_ids = self.tok(question, add_special_tokens=False).input_ids
        tta = torch.tensor([cfg.bos_id] + self.sys_ids + self.role_a, device=self.device)[None]
        ttb = torch.tensor([cfg.boi_id, cfg.eoi_id] + q_ids + self.role_b,
                           device=self.device)[None]
        ea = m.showo.model.embed_tokens(tta)
        eb = m.showo.model.embed_tokens(ttb)
        time_embeds = m.time_embed(torch.tensor([[cfg.und_max_t0]], device=self.device), ea.dtype)
        if hasattr(m, "time_embed_proj"):
            time_embeds = m.time_embed_proj(time_embeds)
        input_embeds = torch.cat(
            [ea, eb[:, :1], time_embeds, image_embeds, eb[:, 1:]], dim=1).to(self.dtype)

        start = tta.shape[1] + 2                      # after [scaffold | boi | time]
        span = slice(start, start + image_embeds.shape[1])
        modality_positions = torch.tensor(
            [tta.shape[1] + 2, cfg.num_mmu_image_tokens], device=self.device)[None, None, :]
        attn = omni_attn_mask_naive(
            input_embeds.size(0), input_embeds.size(1), modality_positions,
            self.device, inverted=True).to(self.dtype)

        out = m.showo.model(inputs_embeds=input_embeds, attention_mask=attn,
                            output_hidden_states=True, use_cache=False)
        idx = _layer_index(layer, len(m.showo.model.layers))
        return out.hidden_states[idx][0], span


@torch.no_grad()
def image_address(reader, name, layer, n_img=8):
    """Mean-pooled hidden state over the image positions, across n_img held-out views."""
    pooled = []
    for p in held_images(name, n_img):
        h, span = reader.hidden(p, "Describe this object.", layer)
        pooled.append(h[span].float().mean(0))
    return torch.stack(pooled).mean(0)


@torch.no_grad()
def name_state(model, tok, name, layer, device):
    """Mean-pooled hidden state over the name's own sub-word positions, averaged over templates."""
    lm = model.showo.model
    idx = _layer_index(layer, len(lm.layers))
    dtype = next(model.parameters()).dtype
    pooled = []
    for t in TEMPLATES:
        text = t.format(name=name)
        ids = tok(text, add_special_tokens=False).input_ids
        want = tok(" " + name, add_special_tokens=False).input_ids
        if text.startswith(name):
            want = tok(name, add_special_tokens=False).input_ids
        pos = None
        for s in range(len(ids) - len(want) + 1):
            if ids[s:s + len(want)] == want:
                pos = list(range(s, s + len(want)))
        if pos is None:
            continue
        x = lm.embed_tokens(torch.tensor([ids], device=device)).to(dtype)
        out = lm(inputs_embeds=x, output_hidden_states=True, use_cache=False)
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
                    help="POSITIVE CONTROL, one real English word per name. Rotates each pseudo-name "
                         "onto the state of a real word instead of onto a visual address, using the "
                         "identical code path. If the model then draws the real word's object, the "
                         "hook, the fingerprint and the rotation all work, and a floor score with "
                         "visual addresses is a fact about visual addresses on this host rather "
                         "than a bug in this script.")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="scale on the closed-form delta. The closed form deliberately preserves "
                         "the name state's own deviation norm, which fixes the edit's size to a "
                         "property of the host's residual stream; alpha>1 separates 'this host has "
                         "no usable window here' from 'the closed form under-shoots on this host'.")
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--n_addr_imgs", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    model, vae_model, tok, cfg = build_showo2(device=device)
    bank = args.bank_names or args.names

    reader = UndReader(model, vae_model, tok, cfg)
    print(f"[patch] reading addresses at layer {args.layer} ...", flush=True)
    if args.word_target:
        assert len(args.word_target) == len(args.names), "one target word per name"
        v = torch.stack([name_state(model, tok, w, args.layer, device) for w in args.word_target])
    else:
        v = torch.stack([image_address(reader, n, args.layer, args.n_addr_imgs)
                         for n in args.names])
    t = torch.stack([name_state(model, tok, n, args.layer, device) for n in args.names])
    delta = closed_form(t, v, shuffle_seed=0 if args.shuffle else None) * args.alpha
    rel = (delta.norm(dim=-1) / t.norm(dim=-1)).mean().item()
    # the alignment the edit achieves, by construction: centred cosine of patched name to address
    tc = (t + delta) - (t + delta).mean(0, keepdim=True)
    vc = v - v.mean(0, keepdim=True)
    cos = F.cosine_similarity(tc, vc, dim=-1).mean().item()
    print(f"[patch] |delta|/|state| = {rel:.3f}   centred cos(patched name, address) = {cos:.4f}",
          flush=True)

    patch = Showo2Patch(model, tok, args.names, args.layer, device)
    patch.delta.copy_(delta)

    dino = Dino(device=device)
    gen = Showo2Gen(model, vae_model, tok, cfg)
    protos = {n: torch.stack([dino.embed(Image.open(p).convert("RGB"))
                              for p in held_images(n, 8)]).mean(0) for n in bank}
    names_b = list(protos.keys())
    P = torch.stack([protos[n] for n in names_b])

    per = {}
    for name in args.names:
        hits, sims = 0, []
        n_apply0 = patch.n_apply
        for i in range(args.n_gen):
            torch.manual_seed(1000 + i)
            img = gen.generate(f"a photo of a {name}")
            e = dino.embed(img)
            s = P @ e
            hits += int(names_b[int(s.argmax())] == name)
            sims.append(float(s[names_b.index(name)]))
        per[name] = {"top1_hit_rate": hits / args.n_gen,
                     "mean_sim_correct": float(np.mean(sims)),
                     "chance": 1.0 / len(names_b),
                     "n_apply": patch.n_apply - n_apply0}
        print(f"  [gen] {name:12s} top1={per[name]['top1_hit_rate']:.3f} "
              f"sim={per[name]['mean_sim_correct']:.3f} "
              f"applied={per[name]['n_apply']}", flush=True)
        assert per[name]["n_apply"] > 0, (
            f"the patch never fired while generating for {name}: the name's sub-word tokens were "
            f"not found in the generation pass, so a floor score here would mean nothing")

    out = {"arch": "show-o2-1.5b", "n_layers": patch.n_layers, "layer": args.layer,
           "shuffle": args.shuffle, "alpha": args.alpha,
           "word_target": args.word_target,
           "delta_rel_norm": rel, "centred_cos": cos,
           "names": args.names, "bank": names_b, "generation": per,
           "n_locate": patch.n_locate, "n_apply": patch.n_apply,
           "mean_top1": float(np.mean([r["top1_hit_rate"] for r in per.values()]))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[patch] layer {args.layer}: mean top1 = {out['mean_top1']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
