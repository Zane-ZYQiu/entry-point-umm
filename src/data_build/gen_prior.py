# Class-prior images for the prior-preservation baseline (third review: compare against a
# preservation-aware generative recipe, not only plain generative LoRA).
#
# DreamBooth-style prior preservation: the base model's own images of each concept's CLASS
# ("a photo of a crown") are mixed into the generation training set under class-word captions, so
# the adapter is penalised for drifting the class away from what the base model draws.
#
#   python -m src.data_build.gen_prior --names <group names> --out data/prior --n 60 --gpu 0
import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))
CONCEPTS = os.path.join(REPO, "data", "concepts_real")
PRIOR_TEMPLATES = ["a photo of a {c}", "a {c}", "a picture of a {c}", "an image of a {c}"]


def category(name):
    glb = json.load(open(os.path.join(CONCEPTS, name, "meta.json")))["glb"]
    return glb.split("/objaverse_glb/")[1].split("/")[0]


def class_word(cat):
    return cat.replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60, help="prior images per class")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH
    cats = sorted({category(n) for n in args.names})
    todo = [c for c in cats
            if len([f for f in os.listdir(os.path.join(args.out, c, "train"))
                    if f.endswith(".png")] if os.path.isdir(os.path.join(args.out, c, "train"))
                   else []) < args.n]
    print(f"[prior] classes {cats}; to generate {todo}", flush=True)
    if not todo:
        return
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(DEFAULT_MODEL_PATH, device=device)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    for c in todo:
        d = os.path.join(args.out, c, "train")
        os.makedirs(d, exist_ok=True)
        for k in range(args.n):
            p = os.path.join(d, f"{c}_{k:03d}.png")
            if os.path.exists(p):
                continue
            torch.manual_seed(880_000 + k)
            prompt = PRIOR_TEMPLATES[k % len(PRIOR_TEMPLATES)].format(c=class_word(c))
            out = inf(text=prompt, image_shapes=(512, 512), num_timesteps=30,
                      cfg_text_scale=4.0, cfg_img_scale=1.0)
            img = out.get("image")
            if img is None:
                continue
            img.convert("RGB").save(p + ".tmp", format="PNG")
            os.replace(p + ".tmp", p)
        print(f"[prior] {c}: {len(os.listdir(d))} images", flush=True)
    open(os.path.join(args.out, "_done_" + "_".join(sorted(args.names))[:200]), "w").write("ok")


if __name__ == "__main__":
    main()
