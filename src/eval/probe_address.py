# Semantic-address retrieval (SAR): the paper's central claim, measured directly.
#
# The thesis is that a concept becomes usable by the other task only insofar as it is written into
# the shared semantic code. Until now that was inferred from task metrics. This probe measures it.
#
# The pretrained model already assigns each of these novel objects a distinct address in the shared
# representation -- pooling its own hidden states over a concept's HELD-OUT images gives eight
# vectors whose centred cosine similarity is strongly off-diagonal-negative, before any training.
# What it lacks is a name pointing there. So:
#
#   SAR_frozen  build the addresses with the BASE model, take each name's text representation from
#               the checkpoint under test, and ask whether the name retrieves its own address
#               among the K. This is literally "did injection write the name into the pretrained
#               semantic code", and nothing about it can be satisfied by the direct task.
#   SAR_self    both sides from the checkpoint under test. Guards the degenerate case where an
#               adapter drags names and images somewhere new together: SAR_self can stay high while
#               SAR_frozen collapses, and only SAR_frozen predicts transfer.
#
# The images are the held-out split -- never seen in training, and never used to build a training
# anchor -- so a Semantic-Anchoring run cannot score well here by memorising its own targets.
#
#   python -m src.eval.probe_address --lora_dir data/exp/ckpt/r_g0_g_all_s480 --out results/probe/x.json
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

from src.model_loader import load_bagel_for_inference, DEFAULT_MODEL_PATH   # noqa
from src.train.anchor import SemanticAnchor, TEMPLATES, HELDOUT_TEMPLATE    # noqa

CONCEPTS = os.path.join(REPO, "data", "concepts_real")


class HeldSplitAnchor(SemanticAnchor):
    """Same machinery as the training anchor, but reading the held-out split per concept."""

    def _collect_images(self, image_dir, n):
        pool = {}
        for name in self.names:
            d = os.path.join(image_dir, name, "held")
            files = sorted(f for f in os.listdir(d) if f.endswith((".png", ".jpg")))
            step = max(1, len(files) // n)
            pool[name] = [os.path.join(d, f) for f in files[::step][:n]]
        return pool


def retrieval(t, v):
    """Top-1 accuracy and mean reciprocal rank of name->address retrieval, after centring."""
    tc = F.normalize(t - t.mean(0, keepdim=True), dim=-1)
    vc = F.normalize(v - v.mean(0, keepdim=True), dim=-1)
    S = (tc @ vc.T).float().cpu().numpy()
    k = S.shape[0]
    order = np.argsort(-S, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(k)])
    return {"top1": float((ranks == 1).mean()), "mrr": float((1.0 / ranks).mean()),
            "mean_rank": float(ranks.mean()), "chance_top1": 1.0 / k,
            "per_concept_rank": ranks.tolist(),
            "self_sim": [float(S[i, i]) for i in range(k)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--n_images", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--base_cache", default=None,
                    help="reuse the base model's addresses across checkpoints: written on first "
                         "use, read afterwards. Halves the cost of sweeping many adapters and "
                         "guarantees every one is scored against an IDENTICAL reference.")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    def build(lora_dir):
        model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
            args.model_path, device=device, lora_dir=lora_dir)
        a = HeldSplitAnchor(model, tok, ntk, args.names, CONCEPTS, vitt, device,
                            layer=args.layer, n_ref_images=args.n_images)
        a.fit()
        model.train()                     # the packed-sequence path is the training path...
        for m in model.modules():         # ...but dropout must stay off or the probe is noisy
            if isinstance(m, torch.nn.Dropout):
                m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            t_avg = torch.stack([a._name_embeddings(t).detach().float()
                                 for t in TEMPLATES]).mean(0)
            t_held = a._name_embeddings(HELDOUT_TEMPLATE).detach().float()
        a.close()
        return a.v.float(), t_avg, t_held, model

    v_test, t_test, t_held, model = build(args.lora_dir)
    del model
    torch.cuda.empty_cache()
    if not args.lora_dir:
        v_base = v_test
    elif args.base_cache and os.path.exists(args.base_cache):
        blob = torch.load(args.base_cache, map_location="cpu", weights_only=False)
        assert blob["names"] == args.names, "base_cache was built for different concepts"
        v_base = blob["v"].float().to(v_test.device)
    else:
        v_base, _, _, model = build(None)
        del model
        torch.cuda.empty_cache()
        if args.base_cache:
            os.makedirs(os.path.dirname(args.base_cache) or ".", exist_ok=True)
            torch.save({"v": v_base.cpu(), "names": args.names}, args.base_cache)

    result = {"lora_dir": args.lora_dir, "names": args.names, "layer": args.layer,
              "n_images": args.n_images,
              "SAR_frozen": retrieval(t_test, v_base),
              "SAR_self": retrieval(t_test, v_test),
              "SAR_frozen_heldout_template": retrieval(t_held, v_base)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[probe] SAR_frozen top1={result['SAR_frozen']['top1']:.3f} "
          f"mrr={result['SAR_frozen']['mrr']:.3f} | "
          f"SAR_self top1={result['SAR_self']['top1']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
