# Is the visual address semantically decodable, and is mean-pooling the right way to read it?
#
# Second-review request (TMLR): the semantic-format claim rests on a 2-vs-2 host split, and the VQ
# hosts' failure could come from an inappropriate readout rather than from the address itself. This
# script extracts, with no training, every host's shared-stack hidden states over the held-out views
# of all 56 concepts, at many depths, under several readouts of the image positions:
#
#   mean    the paper's address (mean over all image positions)
#   max     element-wise max over image positions
#   center  mean over the central half of the token grid (renders are object-centred)
#   fg      mean over foreground positions only (mask from the render's uniform background)
#   post    the first position after the image (end-of-image token), a learned summary slot
#   grid2   2x2 spatial cell means, kept separately (spatially structured address)
#   tokens  8 fixed random image positions per view (token-level readout)
#
# plus the text side: each of the 31 Objaverse category words in the same six templates the patch
# uses. Analysis (decodability, category transfer, zero-shot text alignment) is done offline by
# src/eval/address_probe_analyze.py from the saved tensors.
#
#   python -m src.eval.address_probe_hosts --host lumina --out data/exp/addr/lumina.pt --gpu 0
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOSTS_ROOT = os.environ.get("HOSTS_ROOT", os.path.dirname(REPO))   # upstream host checkouts
CONCEPTS = os.path.join(REPO, "data", "concepts_real")
TEMPLATES = ["{name}", "a {name}", "a photo of a {name}", "an image of a {name}",
             "this is a {name}", "a picture of a {name}"]
N_TOK_SAMPLE = 8
CODE0 = 126356          # Lumina-DiMOO: first VQ code id (utils/image_utils.encode_img_with_breaks)


def all_names():
    return list(json.load(open(os.path.join(CONCEPTS, "registry.json"))).keys())


def category(name):
    glb = json.load(open(os.path.join(CONCEPTS, name, "meta.json")))["glb"]
    return glb.split("/objaverse_glb/")[1].split("/")[0]


def held(name, k):
    d = os.path.join(CONCEPTS, name, "held")
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")][:k]


def fg_mask(path, gh, gw):
    """Foreground positions on a gh x gw grid: the renders have a uniform background colour."""
    a = np.asarray(Image.open(path).convert("RGB").resize((gw * 8, gh * 8)), dtype=np.float32) / 255
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    fg = (np.abs(a - bg).max(-1) > 0.08).astype(np.float32)
    cell = fg.reshape(gh, 8, gw, 8).mean((1, 3))
    m = torch.from_numpy(cell.reshape(-1) > 0.25)
    return m if m.sum() >= 4 else torch.ones(gh * gw, dtype=torch.bool)


def word_positions(ids, want):
    for s in range(len(ids) - len(want) + 1):
        if ids[s:s + len(want)] == want:
            return list(range(s, s + len(want)))
    return None


# ------------------------------------------------------------------------------------- hosts
# Each host returns, for one image: H [L+1, T, D] over the image positions in raster order (index 0
# = embedding output, i = output of block i-1), the grid (gh, gw), and the post-image state [L+1, D].
class Bagel:
    def __init__(self, device):
        sys.path.insert(0, REPO)
        sys.path.insert(0, os.path.join(REPO, "bagel"))
        from src.model_loader import load_bagel_for_inference, DEFAULT_MODEL_PATH
        from data.data_utils import patchify, prepare_attention_mask_per_sample
        self.patchify, self.mask_fn = patchify, prepare_attention_mask_per_sample
        model, _, tok, ntk, _, vitt = load_bagel_for_inference(DEFAULT_MODEL_PATH, device=device)
        model.train()                     # the packed path is the training path; no dropout
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()
        self.model, self.tok, self.ntk, self.vitt, self.device = model, tok, ntk, vitt, device
        self.layers = model.language_model.model.layers
        self.n_layers = len(self.layers)
        self._out = [None] * self.n_layers
        for i, l in enumerate(self.layers):
            l.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(mod, args, out):
            self._out[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return f

    def _run(self, seq, sample_lens, masks, pos_ids):
        und_idx = torch.arange(seq.shape[0], device=self.device)
        self.model.language_model(packed_sequence=seq, sample_lens=sample_lens,
                                  attention_mask=masks, packed_position_ids=pos_ids,
                                  packed_und_token_indexes=und_idx,
                                  packed_gen_token_indexes=und_idx.new_ones(size=[0]))
        return torch.stack([seq.detach()] + self._out)                 # [L+1, T, D]

    @torch.no_grad()
    def image(self, path):
        m = self.model
        p = m.vit_patch_size
        size = (224 // p) * p
        im = Image.open(path).convert("RGB").resize((size, size))
        t = self.vitt(im).to(self.device)
        vit_tokens = self.patchify(t, p)
        n_tok = vit_tokens.shape[0]
        pos = m.get_flattened_position_ids(t.size(1), t.size(2), p,
                                           max_num_patches_per_side=m.vit_max_num_patch_per_side
                                           ).to(self.device)
        seq_len = n_tok + 2
        text_ids = torch.tensor([self.ntk["start_of_image"], self.ntk["end_of_image"]],
                                device=self.device)
        emb = m.language_model.model.embed_tokens(text_ids)
        seq = emb.new_zeros((seq_len, m.hidden_size))
        seq[torch.tensor([0, seq_len - 1], device=self.device)] = emb
        vit_idx = torch.arange(1, n_tok + 1, device=self.device)
        ve = m.vit_model(packed_pixel_values=vit_tokens.to(self.device, emb.dtype),
                         packed_flattened_position_ids=pos,
                         cu_seqlens=torch.tensor([0, n_tok], dtype=torch.int32, device=self.device),
                         max_seqlen=n_tok)
        seq[vit_idx] = (m.connector(ve) + m.vit_pos_embed(pos)).to(seq.dtype)
        masks = [self.mask_fn([seq_len], ["full"], device=self.device)]
        H = self._run(seq, [seq_len], masks, torch.zeros(seq_len, dtype=torch.long,
                                                         device=self.device))
        g = size // p
        return H[:, 1:n_tok + 1], (g, g), H[:, seq_len - 1]

    @torch.no_grad()
    def word(self, w):
        out = []
        for tpl in TEMPLATES:
            prompt = tpl.format(name=w)
            full = self.tok.encode(prompt)
            pos = word_positions(full, self.tok.encode(("" if prompt.startswith(w) else " ") + w))
            if pos is None:
                continue
            ids = [self.ntk["bos_token_id"]] + full + [self.ntk["eos_token_id"]]
            a, b = 1 + pos[0], 2 + pos[-1]
            ids_t = torch.tensor(ids, device=self.device)
            emb = self.model.language_model.model.embed_tokens(ids_t)
            masks = [self.mask_fn([len(ids)], ["causal"], device=self.device)]
            H = self._run(emb, [len(ids)], masks, torch.arange(len(ids), device=self.device))
            out.append(H[:, a:b].float().mean(1))
        return torch.stack(out).mean(0)


class Janus:
    vq = False

    def __init__(self, device):
        root = os.path.join(HOSTS_ROOT, "Janus")
        sys.path.insert(0, root)
        os.chdir(root)
        from inject.loader import build_janus
        from janus.utils.io import load_pil_images
        self.load_pil_images = load_pil_images
        self.model, self.proc, self.tok = build_janus(device=device)
        self.dtype = next(self.model.parameters()).dtype
        self.n_layers = len(self.model.language_model.model.layers)
        self.device = device

    @torch.no_grad()
    def image(self, path):
        conv = [{"role": "User", "content": self.proc.image_tag + "\nDescribe this object.",
                 "images": [path]}, {"role": "Assistant", "content": ""}]
        pi = self.proc(conversations=conv, images=self.load_pil_images(conv),
                       force_batchify=True).to(self.device)
        emb = self.model.prepare_inputs_embeds(**pi).to(self.dtype)
        if self.vq:
            from inject.entry_patch import vq_image_embeds
            emb[pi.images_seq_mask] = vq_image_embeds(self.model, pi, self.dtype)[0]
        out = self.model.language_model.model(inputs_embeds=emb, output_hidden_states=True,
                                              use_cache=False)
        H = torch.stack(out.hidden_states)[:, 0]                       # [L+1, T, D]
        mask = pi.images_seq_mask[0].to(H.device)
        idx = mask.nonzero().squeeze(-1)
        g = int(round(idx.numel() ** 0.5))
        return H[:, idx], (g, g), H[:, idx[-1] + 1]

    @torch.no_grad()
    def word(self, w):
        embed = self.model.language_model.get_input_embeddings()
        out = []
        for tpl in TEMPLATES:
            text = tpl.format(name=w)
            ids = self.tok.encode(text)
            want = self.tok.encode((" " if not text.startswith(w) else "") + w,
                                   add_special_tokens=False)
            pos = word_positions(ids, want)
            if pos is None:
                continue
            x = embed(torch.tensor([ids], device=self.device)).to(self.dtype)
            hs = self.model.language_model.model(inputs_embeds=x, output_hidden_states=True,
                                                 use_cache=False).hidden_states
            out.append(torch.stack(hs)[:, 0, pos].float().mean(1))
        return torch.stack(out).mean(0)


class JanusVQ(Janus):
    """Same model, same LLM, same positions: the image enters through the generation-side VQ path."""
    vq = True


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Lumina:
    def __init__(self, device):
        root = os.path.join(HOSTS_ROOT, "Lumina-DiMOO")
        os.chdir(root)
        ep = _load_module(os.path.join(root, "inject", "entry_patch.py"), "lumina_ep")
        from transformers import AutoTokenizer
        from diffusers import VQModel
        self.ep = ep
        self.tok = AutoTokenizer.from_pretrained(ep.MODEL, trust_remote_code=True)
        self.model = ep.LLaDAForMultiModalGeneration.from_pretrained(
            ep.MODEL, torch_dtype=torch.bfloat16).to(device).eval()
        self.vqvae = VQModel.from_pretrained(ep.MODEL, subfolder="vqvae").to(device)
        self.blocks = self.model.model.transformer.blocks
        self.n_layers = len(self.blocks)
        self.device = device
        self._out = [None] * (self.n_layers + 1)

        def pre(mod, args, kwargs):
            self._out[0] = (kwargs["x"] if "x" in kwargs else args[0]).detach()
        self.blocks[0].register_forward_pre_hook(pre, with_kwargs=True)
        for i, b in enumerate(self.blocks):
            def f(mod, args, out, i=i):
                self._out[i + 1] = (out[0] if isinstance(out, tuple) else out).detach()
            b.register_forward_hook(f)

    def _run(self, ids):
        self.model(input_ids=torch.tensor([ids], device=self.device), infer=True)
        return torch.stack(self._out)[:, 0]                             # [L+1, T, D]

    @torch.no_grad()
    def image(self, path):
        from utils.image_utils import var_center_crop, generate_crop_size_list
        ep = self.ep
        vae_scale = 2 ** (len(self.vqvae.config.block_out_channels) - 1)
        img = Image.open(path).convert("RGB")
        img = var_center_crop(img, crop_size_list=generate_crop_size_list((ep.GEN_PX // 32) ** 2, 32))
        w, h = img.size
        _, _, gh, gw = ep.calculate_vq_params(h, w, vae_scale)
        img_tok = ep.add_break_line(ep.encode_img_with_breaks(img, vqvae=self.vqvae), gh, gw,
                                    new_number=ep.NEW_LINE)
        ids = self.tok(ep.generate_multimodal_understanding_prompt("Describe this object."))["input_ids"]
        seq = ids[:-1] + img_tok + ids[-1:]
        hi = len(ids) - 1 + len(img_tok)
        # Upstream's MMU path (inference/inference_mmu.py) applies add_break_line on top of
        # encode_img_with_breaks, which already breaks rows; the second pass truncates the tail, so
        # only the first ~31 of 32 code rows reach the model. Codes keep raster order, so the grid
        # is the complete rows that survive.
        codes = [i for i in range(len(ids) - 1, hi) if seq[i] >= CODE0]
        rows = len(codes) // gw
        idx = codes[:rows * gw]
        H = self._run(seq)
        return H[:, idx], (rows, gw), H[:, hi]

    @torch.no_grad()
    def word(self, w):
        out = []
        for tpl in TEMPLATES:
            text = tpl.format(name=w)
            ids = self.tok(text)["input_ids"]
            want = self.tok((" " if not text.startswith(w) else "") + w)["input_ids"]
            pos = word_positions(ids, want)
            if pos is None:
                continue
            out.append(self._run(ids)[:, pos].float().mean(1))
        return torch.stack(out).mean(0)


class Omni:
    def __init__(self, device):
        root = os.path.join(HOSTS_ROOT, "Omni-Diffusion")
        os.chdir(root)
        ep = _load_module(os.path.join(root, "inject", "entry_patch.py"), "omni_ep")
        self.inf = ep.OmniRunner(device)
        self.tok, self.model = self.inf.tokenizer, self.inf.model
        self.n_layers = len(self.model.model.layers)
        self.img0 = self.tok.convert_tokens_to_ids("<|image_0|>")
        self.device = device

    def _run(self, ids):
        out = self.model.model(input_ids=torch.tensor([ids], device=self.device),
                               output_hidden_states=True, use_cache=False, return_dict=True)
        return torch.stack(out.hidden_states)[:, 0]

    @torch.no_grad()
    def image(self, path):
        toks = self.inf.image_tokens(path)
        body = "".join(f"<|image_{i}|>" for i in toks)
        msg = [{"role": "user", "content": "Describe this object.\n<|begin_of_image|>"
                + body + "<|end_of_image|>"}]
        ids = self.tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
        t = torch.tensor(ids)
        idx = (t >= self.img0).nonzero().squeeze(-1)
        g = int(round(idx.numel() ** 0.5))
        assert g * g == idx.numel(), idx.numel()
        H = self._run(ids)
        return H[:, idx.to(H.device)], (g, g), H[:, int(idx[-1]) + 1]

    @torch.no_grad()
    def word(self, w):
        out = []
        for tpl in TEMPLATES:
            text = tpl.format(name=w)
            ids = self.tok.encode(text, add_special_tokens=False)
            want = self.tok.encode((" " if not text.startswith(w) else "") + w,
                                   add_special_tokens=False)
            pos = word_positions(ids, want)
            if pos is None:
                continue
            out.append(self._run(ids)[:, pos].float().mean(1))
        return torch.stack(out).mean(0)


HOSTS = {"bagel": Bagel, "janus": Janus, "janus_vq": JanusVQ, "lumina": Lumina, "omni": Omni}


def layer_subset(n_layers):
    """hidden_states indices: dense over the shallow window the paper studies, then every 2nd."""
    L = n_layers
    keep = sorted(set(range(0, min(10, L + 1))) | set(range(10, L + 1, 2)) | {L})
    return keep


def pools(H, grid, post, fg, rng_idx):
    """H [L, T, D] (selected layers) -> dict of readouts."""
    gh, gw = grid
    Hf = H.float()
    G = Hf.view(Hf.shape[0], gh, gw, -1)
    ch, cw = gh // 4, gw // 4
    cells = [G[:, i * gh // 2:(i + 1) * gh // 2, j * gw // 2:(j + 1) * gw // 2].mean((1, 2))
             for i in range(2) for j in range(2)]
    return {"mean": Hf.mean(1),
            "max": Hf.max(1).values,
            "center": G[:, ch:gh - ch, cw:gw - cw].mean((1, 2)),
            "fg": Hf[:, fg.to(Hf.device)].mean(1),
            "post": post.float(),
            "grid2": torch.stack(cells, 1),                              # [L, 4, D]
            "tokens": Hf[:, rng_idx.to(Hf.device)]}                      # [L, 8, D]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=list(HOSTS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_views", type=int, default=20)
    ap.add_argument("--names", nargs="*", default=None, help="default: all 56")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    out_path = os.path.abspath(args.out)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda:0"
    names = args.names or all_names()
    cats = [category(n) for n in names]
    words = sorted(set(cats))

    host = HOSTS[args.host](device)
    keep = layer_subset(host.n_layers)
    print(f"[addr] host={args.host} blocks={host.n_layers} layers kept={keep}", flush=True)

    store = {k: [] for k in ("mean", "max", "center", "fg", "post", "grid2", "tokens")}
    meta = {}
    # one file per concept, so a 30-min debug slot that runs out can simply be resubmitted
    parts = out_path + ".parts"
    os.makedirs(parts, exist_ok=True)
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
        for ci, n in enumerate(names):
            part = os.path.join(parts, f"{n}.pt")
            if os.path.exists(part):
                continue
            gen = torch.Generator().manual_seed(ci)
            per = {k: [] for k in store}
            fgf = []
            for p in held(n, args.n_views):
                H, grid, post = host.image(p)
                H, post = H[keep], post[keep]
                fg = fg_mask(p, *grid)
                ridx = torch.randperm(grid[0] * grid[1], generator=gen)[:N_TOK_SAMPLE]
                for k, v in pools(H, grid, post, fg, ridx).items():
                    per[k].append(v.to(torch.bfloat16).cpu())    # fp16 overflows on outlier dims
                fgf.append(float(fg.float().mean()))
            torch.save({"pools": {k: torch.stack(v) for k, v in per.items()}, "grid": grid,
                        "fg_frac": fgf}, part + ".tmp")
            os.replace(part + ".tmp", part)
            print(f"[addr] {ci + 1}/{len(names)} {n} ({cats[ci]}) grid={grid}", flush=True)
        for n in names:
            d = torch.load(os.path.join(parts, f"{n}.pt"), weights_only=False)
            for k in store:
                store[k].append(d["pools"][k])
            meta.setdefault("grid", d["grid"])
            meta.setdefault("fg_frac", []).extend(d["fg_frac"])
        W = torch.stack([host.word(w.replace("_", " "))[keep].to(torch.bfloat16).cpu()
                         for w in words])                                  # [C, L, D]
        assert not torch.isnan(W.float()).any(), "a category word was never located in its prompt"

    blob = {"host": args.host, "n_blocks": host.n_layers, "hs_index": keep,
            "names": names, "cats": cats, "words": words, "word_states": W,
            "grid": meta["grid"], "fg_frac_mean": float(np.mean(meta["fg_frac"]))}
    for k, v in store.items():
        blob[k] = torch.stack(v)                                           # [N, V, L, ...]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(blob, out_path)
    import shutil
    shutil.rmtree(parts, ignore_errors=True)
    print(f"[addr] saved {out_path}: mean {tuple(blob['mean'].shape)}", flush=True)


if __name__ == "__main__":
    main()
