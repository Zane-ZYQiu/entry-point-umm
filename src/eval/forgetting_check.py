# Lightweight, quantitative capability-retention (forgetting) check (proposal 3.3).
# Our concepts are rendered from REAL Objaverse categories (banana, teapot, ...) whose
# ordinary English names the BASE model already knows. We probe general recognition of
# those real category names — "Is there a {real_category} in this image?" (yes) vs a
# wrong real category (no) — on held-out images, and report balanced accuracy for the
# base model vs each injected checkpoint. If injection preserves general capability the
# injected model tracks the base; a large drop signals catastrophic forgetting.
#
#   python -m src.eval.forgetting_check --lora_dir checkpoints/... --out results/main/forget_X.json
import argparse
import json
import os
import random
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, DEFAULT_MODEL_PATH  # noqa
from src.eval.eval_understanding import UnderstandingEvaluator, gather_concept_images  # noqa

CONCEPTS = os.path.join(REPO, "data", "concepts_real")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max_imgs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    namecat = json.load(open(os.path.join(CONCEPTS, "name_category.json")))
    names = list(namecat.keys())
    # real category strings, cleaned for natural phrasing
    cats = {n: namecat[n].replace("_", " ").split("(")[0].strip() for n in names}

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    ev = UnderstandingEvaluator(model, tok, ntk, vitt, seed=args.seed)
    rng = random.Random(args.seed)

    per = {}
    for n in names:
        imgs = gather_concept_images(CONCEPTS, n, "held")[:args.max_imgs]
        if not imgs:
            continue
        others = [cats[m] for m in names if cats[m] != cats[n]]
        # existence with the TRUE real category name (base model knows these words)
        negs = imgs  # same images, asked about a wrong real category -> should be "no"
        # existence() expects (name, pos_imgs, neg_imgs); reuse it with real category as
        # the queried noun and a disjoint concept's images as negatives.
        neg_imgs = gather_concept_images(CONCEPTS, rng.choice([m for m in names if m != n]),
                                         "held")[:args.max_imgs]
        bacc = ev.existence(cats[n], imgs, neg_imgs)
        per[n] = {"category": cats[n], "existence_bacc": bacc}
        print(f"  [forget] {n:10s} ({cats[n]:12s}): bacc={bacc:.3f}", flush=True)

    import numpy as np
    mean = float(np.mean([v["existence_bacc"] for v in per.values()]))
    result = {"lora_dir": args.lora_dir, "mean_real_category_bacc": mean, "per_concept": per}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[forget] mean real-category existence bAcc = {mean:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
