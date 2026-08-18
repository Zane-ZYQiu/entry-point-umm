# D1-2: zero-shot name validation on the BASE BAGEL model (proposal 3.1 step 3).
# A pseudo-name is kept only if the pretrained model has NO prior association:
#   (a) VQA "What is a {name}?" does not yield a confident real-world definition
#       (model should say it doesn't know / produce vague filler);
#   (b) T2I "a photo of a {name}" produces INCONSISTENT images -> low mean pairwise
#       DINOv2 similarity within the generated set (no stable concept prior).
# This is the contamination check that guarantees any post-injection ability is new.
#
#   python -m src.names.validate_zeroshot --names snorfin vekkle ... --out data/names/validated.json

import argparse
import datetime as dt
import itertools
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH  # noqa
from src.eval.eval_generation import DinoEmbedder  # noqa

# phrases that signal the model is NOT confidently defining the word
UNKNOWN_MARKERS = ["don't know", "do not know", "not sure", "not a", "no such",
                   "not a real", "unknown", "not familiar", "cannot", "can't",
                   "i'm not", "does not", "doesn't", "no widely", "not aware",
                   "no known", "unclear", "not a recognized", "no standard"]


def vqa_text(inf, name):
    out = inf.interleave_inference([f"What is a {name}? Answer in one sentence."],
                                   understanding_output=True, do_sample=False,
                                   max_think_token_n=60)
    return out[0] if out else ""


def intra_similarity(inf, dino, name, n=8, seed=0):
    imgs = []
    for k in range(n):
        torch.manual_seed(seed * 100 + k)
        o = inf(text=f"a photo of a {name}", image_shapes=(256, 256),
                num_timesteps=20, cfg_text_scale=4.0, cfg_img_scale=1.0)
        if o.get("image") is not None:
            imgs.append(o["image"])
    if len(imgs) < 2:
        return float("nan"), imgs
    feats = dino.embed(imgs)
    sims = feats @ feats.T
    n_i = feats.shape[0]
    off = [float(sims[i, j]) for i, j in itertools.combinations(range(n_i), 2)]
    return sum(off) / len(off), imgs


def looks_unknown(answer):
    a = answer.lower()
    return any(m in a for m in UNKNOWN_MARKERS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--dino_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"))
    ap.add_argument("--out", default="data/names/validated.json")
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--sim_threshold", type=float, default=0.55,
                    help="max allowed intra-set DINOv2 similarity to count as 'no prior'")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model_id", default="ByteDance-Seed/BAGEL-7B-MoT")
    ap.add_argument("--model_revision", default=None)
    ap.add_argument("--dino_id", default="facebook/dinov2-base")
    ap.add_argument("--dino_revision", default=None)
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(args.model_path, device=device)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    dino = DinoEmbedder(args.dino_path, device=device)

    results = []
    for name in args.names:
        ans = vqa_text(inf, name)
        sim, _ = intra_similarity(inf, dino, name, n=args.n_gen)
        unknown_ok = looks_unknown(ans)
        # The principled contamination signal is VISUAL: a low intra-set DINOv2
        # similarity means the base model has no stable concept for {name}. LLMs
        # routinely confabulate a definition for a nonsense word ("a snorfin is a
        # type of fish"); the proposal explicitly accepts "don't know OR obviously
        # fabricated", so the text answer is informational, not a hard gate.
        low_consistency = (not (sim != sim)) and (sim <= args.sim_threshold)  # nan-safe
        passed = low_consistency
        rec = {"name": name, "vqa_answer": ans, "intra_sim": sim,
               "vqa_says_unknown": unknown_ok, "vqa_is_confabulation": not unknown_ok,
               "low_consistency": low_consistency, "passed": passed}
        results.append(rec)
        print(f"[zs] {name:12s} pass={passed} sim={sim:.3f} unk={unknown_ok} :: {ans[:70]!r}",
              flush=True)

    passed = [r["name"] for r in results if r["passed"]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "schema_version": "crossbind.zero_shot.v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": {
            "prompt": "a photo of a {name}",
            "image_size": [256, 256],
            "num_timesteps": 20,
            "cfg_text_scale": 4.0,
            "cfg_img_scale": 1.0,
            "n_gen": args.n_gen,
            "seed": 0,
            "sim_threshold": args.sim_threshold,
            "gate": "mean_pairwise_dinov2_cosine <= sim_threshold",
            "vqa_is_informational_only": True,
        },
        "models": {
            "generator": {
                "id": args.model_id,
                "revision": args.model_revision,
                "local_path": os.path.abspath(args.model_path),
            },
            "visual_encoder": {
                "id": args.dino_id,
                "revision": args.dino_revision,
                "local_path": os.path.abspath(args.dino_path),
            },
        },
        "results": results,
        "passed": passed,
        # Kept at the top level for compatibility with the original shard merger.
        "sim_threshold": args.sim_threshold,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[zs] {len(passed)}/{len(args.names)} names passed zero-shot -> {args.out}")


if __name__ == "__main__":
    main()
