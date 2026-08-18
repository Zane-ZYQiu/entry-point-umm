# Generator-preservation eval: how much did personalisation DAMAGE general text-to-image ability?
#
# This is the measurement the method's central claim rests on. Injecting a concept with the
# generative objective updates the generation pathway, which is the standard way personalisation
# degrades a model (drifted style, weakened prompt following). Injecting on the understanding side
# leaves the generation expert's weights untouched, so the prediction is: same concept acquired,
# strictly less collateral damage.
#
# Two complementary numbers on a fixed set of ORDINARY prompts (real object categories the base
# model already knows — the same category list the forgetting check uses):
#   prompt_fidelity  mean CLIP-T between each generated image and its prompt. Absolute quality:
#                    does the model still draw what it was asked for?
#   drift            mean DINOv2 / CLIP-I similarity to the BASE model's image for the same prompt
#                    AND the same seed. 1.0 = generator behaviour bit-for-bit preserved; lower =
#                    the generator moved. Requires a cached base-model run (--ref_cache).
#
#   # 1) cache the base model's behaviour
#   python -m src.eval.eval_gen_preservation --out results/method/preserve_base.json \
#       --ref_cache results/method/preserve_base_feats.npz --save_ref
#   # 2) score an injected checkpoint against it
#   python -m src.eval.eval_gen_preservation --lora_dir ckpt/g0_gen \
#       --out results/method/preserve_ginject.json --ref_cache results/method/preserve_base_feats.npz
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
from src.eval.eval_generation import DinoEmbedder                                            # noqa
from src.eval.clip_metrics import ClipScorer                                                 # noqa

CONCEPTS_REAL = os.path.join(REPO, "data", "concepts_real")
# scene prompts exercise compositional prompt-following, not just object identity
SCENE_TEMPLATES = [
    "a photo of a {cat} on a wooden table",
    "a photo of a {cat} in the snow",
]


def build_prompts(n_categories=12, n_scenes=4, seed=0):
    namecat = json.load(open(os.path.join(CONCEPTS_REAL, "name_category.json")))
    cats = sorted({v.replace("_", " ").split("(")[0].strip() for v in namecat.values()})
    rng = np.random.RandomState(seed)
    rng.shuffle(cats)
    prompts = [f"a photo of a {c}" for c in cats[:n_categories]]
    for i in range(n_scenes):
        prompts.append(SCENE_TEMPLATES[i % len(SCENE_TEMPLATES)].format(
            cat=cats[(n_categories + i) % len(cats)]))
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--n_categories", type=int, default=12)
    ap.add_argument("--n_scenes", type=int, default=4)
    ap.add_argument("--n_gen", type=int, default=2, help="images per prompt (seeds are fixed)")
    ap.add_argument("--dino_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"))
    ap.add_argument("--clip_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14"))
    ap.add_argument("--ref_cache", default=None,
                    help="npz of base-model features; written with --save_ref, else read for drift")
    ap.add_argument("--save_ref", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablate_blocks", nargs="+", type=int, default=None,
                    help="decoder blocks made pass-through; this run then measures how much "
                         "GENERAL drawing ability that damage costs, which is the control the "
                         "downstream-computation ablation is compared at")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    if args.ablate_blocks:
        from src.eval.block_ablate import BlockAblator
        abl = BlockAblator(model, args.ablate_blocks)
        print(f"[preserve] blocks made identity: {abl.idxs}", flush=True)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    dino = DinoEmbedder(args.dino_path, device=device)
    clip = ClipScorer(args.clip_path, device=device)

    prompts = build_prompts(args.n_categories, args.n_scenes, seed=0)
    print(f"[preserve] {len(prompts)} prompts x {args.n_gen} images", flush=True)

    dino_feats, clip_feats, per = [], [], {}
    for pi, prompt in enumerate(prompts):
        imgs = []
        for k in range(args.n_gen):
            # the seed is a pure function of (prompt index, k), so the base run and every
            # injected run start from IDENTICAL noise -> differences are the model's, not luck.
            torch.manual_seed(10_000 + pi * 100 + k)
            out = inf(text=prompt, image_shapes=(512, 512), num_timesteps=30,
                      cfg_text_scale=4.0, cfg_img_scale=1.0)
            if out.get("image") is not None:
                imgs.append(out["image"])
        if not imgs:
            continue
        df = dino.embed(imgs)                 # [K, D]
        cf = clip.embed_images(imgs)          # [K, D]
        # pad to n_gen so the cache is a rectangular array across runs
        while df.shape[0] < args.n_gen:
            df = torch.cat([df, df[-1:]], 0)
            cf = torch.cat([cf, cf[-1:]], 0)
        dino_feats.append(df[:args.n_gen].numpy())
        clip_feats.append(cf[:args.n_gen].numpy())
        ct = clip.clip_t(imgs, prompt)
        per[prompt] = {"n_gen": len(imgs), "clip_t": ct}
        print(f"  [preserve] {prompt:44s} clipT={ct:.3f}", flush=True)

    dino_arr = np.stack(dino_feats)   # [P, K, D]
    clip_arr = np.stack(clip_feats)
    result = {"lora_dir": args.lora_dir, "n_prompts": len(per),
              "ablated_blocks": list(args.ablate_blocks or []),
              "prompt_fidelity_clip_t": float(np.mean([v["clip_t"] for v in per.values()])),
              "per_prompt": per}

    if args.ref_cache and args.save_ref:
        os.makedirs(os.path.dirname(args.ref_cache) or ".", exist_ok=True)
        np.savez(args.ref_cache, dino=dino_arr, clip=clip_arr,
                 prompts=np.array(list(per.keys()), dtype=object))
        print(f"[preserve] wrote reference cache {args.ref_cache}")
    elif args.ref_cache and os.path.exists(args.ref_cache):
        ref = np.load(args.ref_cache, allow_pickle=True)
        rd, rc = ref["dino"], ref["clip"]
        n = min(rd.shape[0], dino_arr.shape[0])
        # cosine similarity per (prompt, seed) pair, then averaged
        result["drift_dino_sim"] = float((rd[:n] * dino_arr[:n]).sum(-1).mean())
        result["drift_clip_i"] = float((rc[:n] * clip_arr[:n]).sum(-1).mean())
        print(f"[preserve] vs base: dino_sim={result['drift_dino_sim']:.4f} "
              f"clip_i={result['drift_clip_i']:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[preserve] prompt_fidelity_clip_t={result['prompt_fidelity_clip_t']:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
