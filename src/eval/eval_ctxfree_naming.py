# Naming without the candidates in the context window.
#
# Why this exists. §4.13.2 pointed out that 4-way naming shows the candidate names in the prompt
# next to the image, so any intervention that makes a name's representation image-like can satisfy
# it by matching rather than by knowing. We raised that against our own entry-point sweep -- but the
# same metric is the numerator of the paper's headline transfer number, so the objection is ours to
# answer, not to note.
#
# It is worse than first stated. `reverse_4way` is not the escape hatch it looks like: the name is
# in the prompt and the images are the candidates, so picking the panel that best matches the name's
# state is the *same* matching operation, run the other way round. `existence` has the name in the
# prompt too. Every multiple-choice probe in the suite shares the hole; only `open_naming` does not,
# and that is 0.000 everywhere by construction (§4.2).
#
# So this probe removes the candidates entirely. For each held-out image we score every pseudo-name
# in the group as a CONTINUATION -- "<image> This is a {name}" -- in its own forward pass, and take
# the argmax. No candidate is ever visible in the context being conditioned on, so there is nothing
# to match against.
#
# Two details that matter:
#
#   * PMI, not raw likelihood. Names differ in how probable their sub-words are a priori, which
#     would otherwise decide the argmax. We score log P(name | image, prompt) - log P(name | prompt)
#     so the prior cancels and only what the image contributes remains.
#   * A first-token-only variant. An activation patch fires at the name's own token positions, so it
#     can raise P(later sub-word | earlier sub-word) but cannot touch the probability of the FIRST
#     sub-word, which is predicted from the state before the name begins. That column is therefore
#     immune by construction to the exact shortcut this probe exists to rule out, and it is the one
#     to read if the two disagree.
#
#   python -m src.eval.eval_ctxfree_naming --lora_dir data/exp/ckpt/g0_gen_both \
#       --names <g0 names> --out results/controls/ctxfree_ginject.json
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from data.data_utils import patchify, prepare_attention_mask_per_sample    # noqa: E402
from src.model_loader import load_bagel_for_inference, DEFAULT_MODEL_PATH  # noqa: E402

CONCEPTS = os.path.join(REPO, "data", "concepts_real")
PROMPT = "This is a"


class Scorer:
    """log P(continuation | optional image, prompt) under the und pathway.

    Runs the LM in train mode: every level of BAGEL's LM dispatches forward() on self.training and
    only the training path accepts a packed sequence. torch.no_grad supplies the actual guarantee.
    """

    def __init__(self, model, tokenizer, ntk, vit_transform, device):
        self.m, self.tok, self.ntk = model, tokenizer, ntk
        self.vit_transform, self.device = vit_transform, device
        self._img_cache = {}

    def _image_tokens(self, path, img_size=224):
        if path in self._img_cache:
            return self._img_cache[path]
        from PIL import Image
        p = self.m.vit_patch_size
        img_size = (img_size // p) * p
        im = Image.open(path).convert("RGB").resize((img_size, img_size))
        t = self.vit_transform(im).to(self.device)
        vit_tokens = patchify(t, p)
        pos = self.m.get_flattened_position_ids(
            t.size(1), t.size(2), p,
            max_num_patches_per_side=self.m.vit_max_num_patch_per_side).to(self.device)
        n = vit_tokens.shape[0]
        emb = self.m.vit_model(
            packed_pixel_values=vit_tokens.to(self.device, torch.bfloat16),
            packed_flattened_position_ids=pos,
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=self.device),
            max_seqlen=n)
        emb = self.m.connector(emb) + self.m.vit_pos_embed(pos)
        self._img_cache[path] = emb.detach()
        return self._img_cache[path]

    @torch.no_grad()
    def logprobs(self, name, image_path=None):
        """Per-token log-probabilities of `name` continuing PROMPT, optionally after an image."""
        dev = self.device
        pre_ids = self.tok.encode(PROMPT)
        name_ids = self.tok.encode(" " + name)
        text_ids = [self.ntk["bos_token_id"]] + pre_ids + name_ids

        vit = self._image_tokens(image_path) if image_path else None
        n_vit = 0 if vit is None else vit.shape[0]
        # [bos] [<SOI> vit... <EOI>] prompt name
        seq_len = 1 + (n_vit + 2 if vit is not None else 0) + len(pre_ids) + len(name_ids)
        hidden = self.m.language_model.config.hidden_size
        seq = torch.zeros((seq_len, hidden), dtype=torch.bfloat16, device=dev)

        embed = self.m.language_model.model.embed_tokens
        cur = 0
        seq[cur] = embed(torch.tensor([self.ntk["bos_token_id"]], device=dev))[0]
        cur += 1
        if vit is not None:
            seq[cur] = embed(torch.tensor([self.ntk["start_of_image"]], device=dev))[0]
            cur += 1
            seq[cur:cur + n_vit] = vit.to(seq.dtype)
            cur += n_vit
            seq[cur] = embed(torch.tensor([self.ntk["end_of_image"]], device=dev))[0]
            cur += 1
        tail = torch.tensor(pre_ids + name_ids, dtype=torch.long, device=dev)
        seq[cur:cur + tail.numel()] = embed(tail)
        name_start = cur + len(pre_ids)          # first name token's position

        masks = [prepare_attention_mask_per_sample([seq_len], ["causal"], device=dev)]
        pos_ids = torch.arange(seq_len, device=dev)
        und_idx = torch.arange(seq_len, device=dev)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            h = self.m.language_model.model(
                packed_sequence=seq, sample_lens=[seq_len], attention_mask=masks,
                packed_position_ids=pos_ids, packed_und_token_indexes=und_idx,
                packed_gen_token_indexes=und_idx.new_ones(size=[0]))
            logits = self.m.language_model.lm_head(h[name_start - 1:name_start - 1 + len(name_ids)])
        lp = F.log_softmax(logits.float(), dim=-1)
        tgt = torch.tensor(name_ids, device=dev)
        return lp.gather(-1, tgt[:, None]).squeeze(-1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--concepts_root", default=CONCEPTS)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--split", default="held")
    ap.add_argument("--score_names", nargs="+", default=None,
                    help="score only these concepts' images (default: every name in --names); "
                         "--names stays the candidate pool, so this gives pool-wide production "
                         "(chance 1/len(names)) for a subset of concepts")
    ap.add_argument("--n_images", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, _, tok, ntk, _, vit_tf = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    model.train()                      # packed-sequence path; no_grad does the freezing
    for mod in model.modules():        # keep dropout off while in train mode
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    sc = Scorer(model, tok, ntk, vit_tf, device)

    names = list(args.names)
    # prior term: one no-image pass per candidate, reused for every image
    prior = {n: sc.logprobs(n) for n in names}

    per_concept, first_only = {}, {}
    golds = list(args.score_names) if args.score_names else names
    top5 = {}
    for gold in golds:
        d = os.path.join(args.concepts_root, gold, args.split)
        imgs = sorted(f for f in os.listdir(d) if f.endswith((".png", ".jpg")))[:args.n_images]
        hits_full, hits_first, hits5, n = 0, 0, 0, 0
        for f in imgs:
            path = os.path.join(d, f)
            pmi_full, pmi_first = {}, {}
            for cand in names:
                lp = sc.logprobs(cand, path)
                pmi_full[cand] = float(np.sum(lp) - np.sum(prior[cand]))
                pmi_first[cand] = float(lp[0] - prior[cand][0])
            hits5 += int(gold in sorted(pmi_full, key=pmi_full.get, reverse=True)[:5])
            hits_full += int(max(pmi_full, key=pmi_full.get) == gold)
            hits_first += int(max(pmi_first, key=pmi_first.get) == gold)
            n += 1
        per_concept[gold] = hits_full / max(1, n)
        first_only[gold] = hits_first / max(1, n)
        top5[gold] = hits5 / max(1, n)
        print(f"  [ctxfree] {gold:12s} full={per_concept[gold]:.3f} "
              f"first-token={first_only[gold]:.3f}  (n={n})", flush=True)

    out = {"lora_dir": args.lora_dir, "names": names, "split": args.split,
           "chance": 1.0 / len(names), "prompt": PROMPT,
           "ctxfree_naming": per_concept, "ctxfree_naming_first_token": first_only, "ctxfree_naming_top5": top5,
           "n_candidates": len(names), "scored": golds,
           "mean": float(np.mean(list(per_concept.values()))),
           "mean_first_token": float(np.mean(list(first_only.values())))}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[ctxfree] mean={out['mean']:.3f} first-token={out['mean_first_token']:.3f} "
          f"(chance {out['chance']:.3f}) -> {args.out}")


if __name__ == "__main__":
    main()
