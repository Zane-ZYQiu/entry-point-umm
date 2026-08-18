# C5 control: is the injected binding NAME-SPECIFIC, or just a drift toward the training set?
#
# The U->G transfer result is measured by 24-way DINOv2 retrieval on images generated from
# "a photo of a {name}". A sceptical reading: injection may simply have dragged the generator's
# output distribution toward the (rendered, synthetic-looking) training images, so ANY of the
# injected names would retrieve to SOME injected concept and the hit could be an artifact rather
# than evidence that this name binds to this concept.
#
# This probe answers it by generating from every injected name and recording the FULL retrieval
# distribution over the 24-way bank — a confusion matrix rather than a single diagonal number:
#   diag_rate       retrieved to the concept the prompt asked for   (name-specific binding)
#   ingroup_off     retrieved to a DIFFERENT injected concept       (drift toward the injected set)
#   outgroup        retrieved to a non-injected concept             (no drift)
# Name-specific binding => diag_rate >> ingroup_off. Pure distribution drift => diag_rate is about
# equal to ingroup_off (each ~1/|group|), and the headline transfer number would be an artifact.
#
#   python -m src.eval.eval_crossname --lora_dir ckpt/g0_und_both --names <g0...> --out results/...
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    # NOTE: data/concepts is an early 4-concept pilot set; the real 24-concept set (and the only
    # one that gives a valid 24-way retrieval bank) is data/concepts_real. Defaulting to the pilot
    # set silently produces a bank with almost no out-group prototypes, which makes every generated
    # image "retrieve" to an injected concept and looks exactly like a catastrophic drift finding.
    ap.add_argument("--concepts_root", default="data/concepts_real")
    ap.add_argument("--names", nargs="+", required=True, help="the INJECTED group")
    ap.add_argument("--bank_names", nargs="+", required=True, help="full 24-way bank")
    ap.add_argument("--split", default="held")
    ap.add_argument("--n_gen", type=int, default=8)
    ap.add_argument("--dino_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"))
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
    gev = GenerationEvaluator(inf, dino)
    ref_names, protos = gev.build_reference_bank(args.concepts_root, args.bank_names,
                                                 split=args.split)
    injected = set(args.names)

    confusion, rows = {}, {}
    for name in args.names:
        imgs = gev.generate_for_name(name, n=args.n_gen, seed=args.seed)
        if not imgs:
            continue
        feats = dino.embed(imgs)
        top1 = (feats @ protos.T).argmax(dim=1).tolist()
        retrieved = [ref_names[i] for i in top1]
        counts = {r: retrieved.count(r) for r in sorted(set(retrieved))}
        n = len(retrieved)
        diag = sum(1 for r in retrieved if r == name) / n
        ingroup_off = sum(1 for r in retrieved if r in injected and r != name) / n
        outgroup = sum(1 for r in retrieved if r not in injected) / n
        confusion[name] = counts
        rows[name] = {"n_gen": n, "diag_rate": diag, "ingroup_off": ingroup_off,
                      "outgroup": outgroup}
        print(f"  [crossname] {name:10s} diag={diag:.2f} ingroup_off={ingroup_off:.2f} "
              f"outgroup={outgroup:.2f} | {counts}", flush=True)

    k = len(injected)
    result = {
        "lora_dir": args.lora_dir, "names": args.names, "n_bank": len(ref_names),
        "mean_diag_rate": float(np.mean([r["diag_rate"] for r in rows.values()])),
        "mean_ingroup_off": float(np.mean([r["ingroup_off"] for r in rows.values()])),
        "mean_outgroup": float(np.mean([r["outgroup"] for r in rows.values()])),
        # if injection only caused drift toward the injected set, each injected concept would be
        # retrieved about equally often, i.e. diag ~ 1/k and ingroup_off ~ (k-1)/k
        "drift_null_diag": 1.0 / k,
        "drift_null_ingroup_off": (k - 1) / k,
        "per_concept": rows, "confusion": confusion,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[crossname] diag={result['mean_diag_rate']:.3f} vs drift-null "
          f"{result['drift_null_diag']:.3f} | ingroup_off={result['mean_ingroup_off']:.3f} "
          f"vs null {result['drift_null_ingroup_off']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
