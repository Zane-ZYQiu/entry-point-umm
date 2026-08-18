# Recontextualisation eval: can the injected concept be placed in NEW scenes and styles?
#
# The 24-way retrieval probe in eval_generation only asks "a photo of a {name}" — i.e. exactly the
# phrasing the injection was trained on. A personalized model is only useful if the concept also
# composes with unseen contexts, and the classic failure mode of generative-side personalization is
# that it overfits the training views and stops responding to the rest of the prompt.
#
# Per (concept, context) we report:
#   identity_sim    DINOv2 cosine similarity to the concept's reference prototype
#   identity_top1   N-way DINOv2 retrieval hit rate (identity survived the context change)
#   context_clip_t  CLIP similarity to a context PROBE that names only the scene, never the
#                   pseudo-word (see clip_metrics) -> did the requested context get rendered
#
#   python -m src.eval.eval_recontext --lora_dir ckpt/... --names snorfin ... --out results/...
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH  # noqa
from src.eval.eval_generation import DinoEmbedder, GenerationEvaluator                      # noqa
from src.eval.clip_metrics import ClipScorer                                                # noqa

# (prompt template, context probe for CLIP-T). The probe deliberately says "object" instead of the
# pseudo-word so context fidelity is scored independently of identity.
CONTEXTS = [
    ("a photo of a {name} in the snow", "a photo of an object in the snow"),
    ("a photo of a {name} on a sandy beach", "a photo of an object on a sandy beach"),
    ("a photo of a {name} in a green forest", "a photo of an object in a green forest"),
    ("a photo of a {name} on a wooden table", "a photo of an object on a wooden table"),
    ("an oil painting of a {name}", "an oil painting"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    # data/concepts is an early 4-concept pilot set; data/concepts_real is the real 24-concept set.
    ap.add_argument("--concepts_root", default="data/concepts_real")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--bank_names", nargs="+", default=None)
    ap.add_argument("--split", default="held")
    ap.add_argument("--n_gen", type=int, default=4, help="images per (concept, context)")
    ap.add_argument("--dino_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"))
    ap.add_argument("--clip_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14"))
    ap.add_argument("--save_images", default=None, help="optional dir to dump samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    dino = DinoEmbedder(args.dino_path, device=device)
    clip = ClipScorer(args.clip_path, device=device)

    bank_names = args.bank_names or args.names
    gev = GenerationEvaluator(inf, dino)
    ref_names, protos = gev.build_reference_bank(args.concepts_root, bank_names, split=args.split)

    per = {}
    for name in args.names:
        ci = ref_names.index(name) if name in ref_names else -1
        per[name] = {}
        for ctx_i, (tmpl, probe) in enumerate(CONTEXTS):
            prompt = tmpl.format(name=name)
            imgs = []
            for k in range(args.n_gen):
                torch.manual_seed(args.seed * 1000 + ctx_i * 100 + k)
                out = inf(text=prompt, image_shapes=(512, 512), num_timesteps=30,
                          cfg_text_scale=4.0, cfg_img_scale=1.0)
                if out.get("image") is not None:
                    imgs.append(out["image"])
            if not imgs:
                per[name][tmpl] = {"n_gen": 0}
                continue
            feats = dino.embed(imgs)
            sims = feats @ protos.T
            rec = {
                "prompt": prompt, "n_gen": len(imgs),
                "identity_sim": float(sims[:, ci].mean()) if ci >= 0 else float("nan"),
                "identity_top1": float((sims.argmax(dim=1) == ci).float().mean()) if ci >= 0
                                 else float("nan"),
                "context_clip_t": clip.clip_t(imgs, probe),
            }
            per[name][tmpl] = rec
            print(f"  [recontext] {name:10s} | {tmpl:42s} id_sim={rec['identity_sim']:.3f} "
                  f"top1={rec['identity_top1']:.2f} clipT={rec['context_clip_t']:.3f}", flush=True)
            if args.save_images:
                d = os.path.join(args.save_images, name)
                os.makedirs(d, exist_ok=True)
                for j, im in enumerate(imgs):
                    im.save(os.path.join(d, f"ctx{ctx_i}_{j}.png"))

    def agg(key):
        vals = [r[key] for n in per for r in per[n].values() if key in r and r[key] == r[key]]
        return float(np.mean(vals)) if vals else float("nan")

    result = {
        "lora_dir": args.lora_dir, "names": args.names, "n_contexts": len(CONTEXTS),
        "mean_identity_sim": agg("identity_sim"),
        "mean_identity_top1": agg("identity_top1"),
        "mean_context_clip_t": agg("context_clip_t"),
        "chance_top1": 1.0 / max(1, len(ref_names)),
        "per_concept": per,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[recontext] identity_sim={result['mean_identity_sim']:.3f} "
          f"identity_top1={result['mean_identity_top1']:.3f} "
          f"context_clip_t={result['mean_context_clip_t']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
