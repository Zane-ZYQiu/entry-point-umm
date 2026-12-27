# Entry-point sweep on Omni-Diffusion, with no training at all.
#
# Fifth host, and the one chosen to break a confound rather than to add a number. After four hosts
# the split was: the patch works on BAGEL and Janus, and is inert on Show-o2 and Harmon. The obvious
# suspicion was the backbone, since both failures run Qwen2.5-1.5B-Instruct -- but BAGEL's shared
# expert is Qwen2.5-7B, so the Qwen family is not the discriminator, and Janus succeeds at 1.5B, so
# scale is not either. What the two failures actually share is one specific instruction-tuned small
# checkpoint, fully confounded with everything else about those two models.
#
# Omni-Diffusion isolates the generation paradigm while holding the backbone at BAGEL's. Its stack is
# Dream-7B, which is initialised from Qwen2.5-7B -- the same base and the same geometry as BAGEL's
# shared expert (28 blocks, hidden 3584, intermediate 18944) -- but generation is MASKED DISCRETE
# DIFFUSION with bidirectional attention and no autoregression anywhere. So:
#
#   * if the window appears here, it survives a complete change of generation paradigm, and the two
#     nulls are localised to those two hosts rather than to the method;
#   * if it does not, the backbone is not the precondition either, and whatever governs portability
#     is something about how each model was adapted.
#
# Mechanically this is the easiest host so far: images ARE tokens. The image tokenizer (MagViT-v2)
# turns a picture into `<|image_k|>` ids that live in the same vocabulary and the same embedding
# table as text, so the visual address is just the hidden state at those positions -- no separate
# vision tower, no fusion projector, no modality-specific pooling mask.
#
#   python inject/entry_patch.py --names ... --layer 3 --out r.json --gpu 0
import argparse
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
# `speech_tokenizer` / `flow_inference` (GLM-4-Voice) are imported at module scope by the image
# tokenizer but used only on the speech path, and that submodule is not checked out.
sys.path.insert(0, os.path.join(REPO, "inject", "_stubs"))

# The image tokenizer module imports torchaudio at module scope for the speech path only, and pip
# cannot reach PyPI for it here. The stub needs a real ModuleSpec: transformers probes optional
# dependencies with importlib.util.find_spec, which raises on a bare ModuleType.
if "torchaudio" not in sys.modules:
    import importlib.machinery as _machinery
    import types as _types
    _ta = _types.ModuleType("torchaudio")
    _ta.__spec__ = _machinery.ModuleSpec("torchaudio", loader=None)
    _ta.__version__ = "0.0.0"
    sys.modules["torchaudio"] = _ta


def _install_package_shim():
    """Make `omni_diffusion.data.processor.image_processor` importable without its training stack.

    The repo's package __init__ files import the full training pipeline eagerly: reaching the IMAGE
    tokenizer pulls in `omni_diffusion.data.build` (HF datasets, DeepSpeed) and the SenseVoice audio
    encoder. None of that is on our path -- we tokenize images and run text-to-image, nothing else.

    Rather than install a training stack we never call, we pre-register namespace-only stand-ins for
    the intermediate packages, each carrying the real directory on `__path__`. Python then finds the
    genuine leaf modules underneath while skipping the `__init__` files that do the eager importing,
    so `image_processor.py` and `modeling_magvitv2.py` are the real, unmodified upstream code.
    """
    import types
    for name, rel in [("omni_diffusion", "omni_diffusion"),
                      ("omni_diffusion.data", "omni_diffusion/data"),
                      ("omni_diffusion.data.processor", "omni_diffusion/data/processor"),
                      ("omni_diffusion.models", "omni_diffusion/models")]:
        if name in sys.modules:
            continue
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(REPO, rel)]
        sys.modules[name] = m


def _chat_template():
    """The chat template the repo overrides the tokenizer's with, read without importing it.

    tools/inference.py sets `chat_template = qwen2_chat_template` when building the tokenizer, so
    using the tokenizer_config default would silently change the prompt format. We lift the literal
    out of the source with ast rather than transcribing a large jinja string by hand.
    """
    import ast
    src = open(os.path.join(REPO, "tools", "inference.py")).read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "qwen2_chat_template":
            return ast.literal_eval(node.value)
    raise RuntimeError("qwen2_chat_template not found in tools/inference.py")

CONCEPTS = os.path.join(os.environ.get("UMM_REPO", ".."), "data/concepts_real")
DINO = os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base")
MODEL = os.path.join(os.environ.get("UMM_MODELS", "models"), "Omni-Diffusion")
IMG_TOK = os.path.join(os.environ.get("UMM_MODELS", "models"), "magvitv2")

TEMPLATES = ["{name}", "a {name}", "a photo of a {name}", "an image of a {name}",
             "this is a {name}", "a picture of a {name}"]
EMBED_LAYER = -2
FINAL_LAYER = -1


def held_images(name, k=0):
    import glob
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
class OmniPatch:
    """One D-vector per concept, added to the shared stack's residual stream at one site.

    Same fingerprint design as the other hosts: find the name's sub-word ids by matching the
    incoming embeddings at layer 0, so neither the understanding pass nor the diffusion sampler has
    to know the injector exists. Discrete diffusion re-runs the whole sequence at every unmasking
    step, so the hooks fire many times per image; `n_apply` records it.
    """

    def __init__(self, model, tokenizer, names, layer, device, n_probe=32, seed=0):
        self.model, self.layer, self.names = model, layer, list(names)
        lm = model.model                                   # DreamBaseModel
        hidden = lm.config.hidden_size
        self.n_layers = len(lm.layers)
        self.delta = torch.zeros(len(names), hidden, device=device, dtype=torch.float32)

        emb = lm.embed_tokens.weight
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

        self._hits = None
        self.n_locate, self.n_apply = 0, 0
        self._handles = [lm.layers[0].register_forward_pre_hook(self._locate, with_kwargs=True)]
        if layer != EMBED_LAYER:
            tgt = lm.layers[self.n_layers - 1] if layer == FINAL_LAYER else lm.layers[layer]
            self._handles.append(tgt.register_forward_hook(self._apply))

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


def _layer_index(layer, n_layers):
    if layer == EMBED_LAYER:
        return 0
    if layer == FINAL_LAYER:
        return n_layers
    return layer + 1


class OmniRunner:
    """Minimal stand-in for the repo's S2SInference, image path only.

    Holds the model, tokenizer and MagViT-v2 tokenizer, and reproduces exactly two things from
    tools/inference.py: the T2I prompt/generate call and the image-token decode. No audio.
    """

    def __init__(self, device):
        from transformers import AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        _install_package_shim()
        from omni_diffusion.data.processor.image_processor import ImageProcessor  # noqa: E402

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, trust_remote_code=True, chat_template=_chat_template())

        # DreamBaseModel.__init__ unconditionally builds a SenseVoice AudioEncoder, whose FunASR
        # frontend registry lookup returns None against the funasr release available here. That
        # encoder only consumes audio inputs, which this experiment never supplies, so rather than
        # pin a speech stack to make an unused branch construct, we replace the class with an inert
        # module before instantiation. Its checkpoint weights simply go unloaded; the shared
        # transformer, the embedding table and the image path are untouched. Calling it raises.
        cls = get_class_from_dynamic_module("modeling_dream.DreamModel", MODEL)
        dream_mod = sys.modules[cls.__module__]

        class _NoAudioEncoder(torch.nn.Module):
            def __init__(self, *a, **k):
                super().__init__()

            def forward(self, *a, **k):
                raise RuntimeError(
                    "AudioEncoder is disabled: this experiment runs no audio path.")

        dream_mod.AudioEncoder = _NoAudioEncoder
        self.model = cls.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2").to(device).eval()
        self.image_processor = ImageProcessor(IMG_TOK, "dynamic", image_size=512,
                                              normalize_type="imagenet",
                                              min_patch_grid=1, max_patch_grid=12)
        self.image_processor.image_tokenizer.rank = 0
        self.image_processor.load_model()
        self.device = device
        self.image_offset = self.tokenizer.convert_tokens_to_ids("<|image_0|>")
        self.audio_offset = self.tokenizer.convert_tokens_to_ids("<|audio_0|>")

    def image_tokens(self, path):
        t = self.image_processor.process_images_with_subpatch(path, 512)
        return self.image_processor.get_image_token(t)[0].tolist()

    @torch.no_grad()
    def generate_image(self, prompt, steps):
        """T2I exactly as tools/inference.py does it, minus the audio branch."""
        messages = [{"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True,
                                                 add_generation_prompt=True)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        outputs, _ = self.model.generate(
            input_ids, audios=None, audio_indices=None, temperature=0.0, top_p=0.9,
            steps=steps, max_new_tokens=steps, alg="entropy-penalty", cfg=0.0,
            tokenizer=self.tokenizer, add_boa_token=0, max_position_penalty=2.0,
            repeat_penalty=1.2, output_text_only=False, task="T2I")
        img_toks = []
        for tid in outputs[0][input_ids.shape[1]:]:
            if self.audio_offset <= tid < self.audio_offset + 16384:
                continue
            if tid >= self.image_offset:
                img_toks.append(tid - self.image_offset)
        if not img_toks:
            return None
        if len(img_toks) < 256:
            img_toks += [img_toks[-1]] * (256 - len(img_toks))
        gen = torch.stack(img_toks, dim=0).unsqueeze(0)
        gen = torch.clamp(gen, max=8192 - 1, min=0)
        dec = self.image_processor.image_tokenizer.image_tokenizer.decode_code(gen[:, :256])
        dec = torch.clamp((dec + 1.0) / 2.0, min=0.0, max=1.0) * 255.0
        dec = dec.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        return dec[:, :, :, [2, 1, 0]][0]          # BGR -> RGB, as upstream does


@torch.no_grad()
def image_address(inf, name, layer, device, n_img=8, pool="mean"):
    """Mean-pooled hidden state over the image-token positions, across n_img held-out views.

    Images are discrete ids in the shared vocabulary, so the address is read from exactly the
    positions the understanding direction reads: every token at or above the `<|image_0|>` offset.
    """
    tok = inf.tokenizer
    model = inf.model
    img0 = tok.convert_tokens_to_ids("<|image_0|>")
    idx = _layer_index(layer, len(model.model.layers))
    pooled = []
    for p in held_images(name, n_img):
        toks = inf.image_processor.process_images_with_subpatch(p, 512)
        toks = inf.image_processor.get_image_token(toks)[0].tolist()
        body = "".join(f"<|image_{i}|>" for i in toks)
        messages = [{"role": "user",
                     "content": "Describe this object.\n<|begin_of_image|>"
                                + body + "<|end_of_image|>"}]
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.model(input_ids=ids_t, output_hidden_states=True, use_cache=False,
                          return_dict=True)
        h = out.hidden_states[idx][0]
        mask = ids_t[0] >= img0
        assert mask.any(), "no image tokens found in the understanding sequence"
        pos = mask.nonzero().squeeze(-1)
        g = int(round(pos.numel() ** 0.5))
        pooled.append(_readout(h, pos, (g, g), p, pool))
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
def name_state(inf, name, layer, device):
    """Mean-pooled hidden state over the name's own sub-word positions, averaged over templates."""
    tok, model = inf.tokenizer, inf.model
    idx = _layer_index(layer, len(model.model.layers))
    pooled = []
    for t in TEMPLATES:
        text = t.format(name=name)
        ids = tok.encode(text, add_special_tokens=False)
        want = tok.encode(" " + name, add_special_tokens=False)
        if text.startswith(name):
            want = tok.encode(name, add_special_tokens=False)
        pos = None
        for s in range(len(ids) - len(want) + 1):
            if ids[s:s + len(want)] == want:
                pos = list(range(s, s + len(want)))
        if pos is None:
            continue
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.model(input_ids=ids_t, output_hidden_states=True, use_cache=False,
                          return_dict=True)
        pooled.append(out.hidden_states[idx][0][pos].float().mean(0))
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
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda:0"
    # tools/inference.py imports torchaudio at module scope purely for the speech tasks, and the
    # cluster's pip cannot reach PyPI through the available proxy. We run only T2I and image
    # understanding, and pass audio_tokenizer_type=None, so nothing in our path touches it. Stub it
    # rather than install a large dependency we will never call.
    inf = OmniRunner(device)
    bank = args.bank_names or args.names

    print(f"[patch] reading addresses at layer {args.layer} ...", flush=True)
    if args.word_target:
        assert len(args.word_target) == len(args.names), "one target word per name"
        v = torch.stack([name_state(inf, w, args.layer, device) for w in args.word_target])
    else:
        v = torch.stack([image_address(inf, n, args.layer, device, args.n_addr_imgs,
                                       pool=args.pool) for n in args.names])
    t = torch.stack([name_state(inf, n, args.layer, device) for n in args.names])
    delta = closed_form(t, v, shuffle_seed=0 if args.shuffle else None) * args.alpha
    rel = (delta.norm(dim=-1) / t.norm(dim=-1)).mean().item()
    tc = (t + delta) - (t + delta).mean(0, keepdim=True)
    vc = v - v.mean(0, keepdim=True)
    cos = F.cosine_similarity(tc, vc, dim=-1).mean().item()
    print(f"[patch] |delta|/|state| = {rel:.3f}   centred cos = {cos:.4f}", flush=True)

    patch = OmniPatch(inf.model, inf.tokenizer, args.names, args.layer, device)
    patch.delta.copy_(delta)

    dino = Dino(device=device)
    protos = {n: torch.stack([dino.embed(Image.open(p).convert("RGB"))
                              for p in held_images(n, 8)]).mean(0) for n in bank}
    names_b = list(protos.keys())
    P = torch.stack([protos[n] for n in names_b])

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
            img = inf.generate_image(
                "Generate an image based on the provided text description.\n"
                f"a photo of a {name}", args.steps)
            if img is None:
                continue
            e = dino.embed(Image.fromarray(img))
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

    out = {"arch": "omni-diffusion-7b", "n_layers": patch.n_layers, "layer": args.layer,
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
