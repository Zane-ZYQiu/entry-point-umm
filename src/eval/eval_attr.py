# Attribute concepts (third review, experiment C): is a novel ATTRIBUTE usable by generation?
#
# Each pseudo-word names a surface pattern (src/render/blender_render_attr.py). The prompt puts the
# word on an object the attribute was never rendered on: "a photo of a <word> <object>". Scoring is
# attribute retrieval among the 8 attributes rendered ON THAT SAME OBJECT (held-out views), so object
# shape cannot help and chance is 1/8. Scored under DINOv2 and CLIP on the same generations.
#
#   python -m src.eval.eval_attr --lora_dir <hidden patch dir> --out results/rebuttal/attr_x.json
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))
from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH  # noqa
from src.eval.eval_generation import DinoEmbedder, ClipEmbedder                          # noqa

ATTR_ROOT = os.path.join(REPO, "data", "attr_concepts")
WORDS = ["zorvic", "plenth", "quarnel", "vesquin", "trimbel", "glorfen", "nubrisk", "skavet"]
HELD_OBJECTS = ["mug", "barrel", "penguin", "backpack"]
# Real-word descriptions of the same patterns: a ceiling for how well ANY text route can make BAGEL
# draw the attribute on these objects, against which the pseudo-word conditions are read.
DESCRIPTIONS = ["teal and orange striped", "magenta and yellow checkered",
                "navy blue with cream polka-dot", "green and white marbled",
                "violet brick-patterned", "red and sky-blue concentric-ringed",
                "pink and dark green swirl-patterned", "gold with brown cracked-cell patterned"]
CLIP_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14")


def prototypes(emb, obj):
    P = []
    for w in WORDS:
        paths = sorted(glob.glob(os.path.join(ATTR_ROOT, w, "held", f"{w}_{obj}_*.png")))
        assert paths, (w, obj)
        f = emb.embed([Image.open(p).convert("RGB") for p in paths])
        P.append(F.normalize(f.mean(0, keepdim=True), dim=-1))
    return torch.cat(P)                                                     # [8, D]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--n_gen", type=int, default=4, help="images per (word, object)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--desc", action="store_true",
                    help="ceiling: prompt with the real-word description instead of the pseudo-word")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        DEFAULT_MODEL_PATH, device=device, lora_dir=args.lora_dir)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    embs = {"dino": DinoEmbedder(device=device), "clip": ClipEmbedder(CLIP_PATH, device=device)}
    protos = {(e, o): prototypes(embs[e], o) for e in embs for o in HELD_OBJECTS}

    per = {}
    for wi, w in enumerate(WORDS):
        hits = {e: [] for e in embs}
        for o in HELD_OBJECTS:
            imgs = []
            for k in range(args.n_gen):
                torch.manual_seed(990_000 + wi * 100 + HELD_OBJECTS.index(o) * 10 + k)
                word = DESCRIPTIONS[wi] if args.desc else w
                out = inf(text=f"a photo of a {word} {o}", image_shapes=(512, 512), num_timesteps=30,
                          cfg_text_scale=4.0, cfg_img_scale=1.0)
                if out.get("image") is not None:
                    imgs.append(out["image"].convert("RGB"))
                    if args.image_dir:
                        os.makedirs(args.image_dir, exist_ok=True)
                        out["image"].save(os.path.join(args.image_dir, f"{w}_{o}_{k}.jpg"))
            for e, emb in embs.items():
                s = emb.embed(imgs) @ protos[(e, o)].T                       # [n, 8]
                hits[e] += (s.argmax(1) == wi).float().tolist()
        per[w] = {f"top1_{e}": float(np.mean(h)) for e, h in hits.items()}
        print(f"  [attr] {w}: " + " ".join(f"{k}={v:.3f}" for k, v in per[w].items()), flush=True)

    res = {"lora_dir": args.lora_dir, "desc": args.desc, "words": WORDS, "objects": HELD_OBJECTS,
           "n_gen": args.n_gen, "chance": 1 / len(WORDS), "per_word": per,
           **{f"mean_top1_{e}": float(np.mean([p[f"top1_{e}"] for p in per.values()]))
              for e in embs}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[attr] dino={res['mean_top1_dino']:.3f} clip={res['mean_top1_clip']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
