# D1-2/D3-4: evaluation driver. Given a (base or LoRA-adapted) model and a set of
# concepts, runs the understanding-side and/or generation-side probes and writes
# per-concept accuracies. The same script produces:
#   * C0 zero-shot baseline   (base model, no LoRA)
#   * C1 direct upper bound    (LoRA trained in direction X, evaluated in direction X)
#   * cross-task transfer      (LoRA trained in X, evaluated in the OTHER direction)
# TransferRate/asymmetry are then computed by combining these JSONs (src.eval.metrics).
#
#   python -m src.eval.run_eval --concepts_root data/concepts --names snorfin vekkle ... \
#       --sides und gen --lora_dir checkpoints/g0_both --out results/g0_cross.json --gpu 0

import argparse
import glob
import json
import os
import random
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH  # noqa
from src.eval.eval_understanding import UnderstandingEvaluator, gather_concept_images  # noqa
from src.eval.eval_generation import DinoEmbedder, GenerationEvaluator  # noqa


def run_understanding(model, tok, ntk, vitt, concepts_root, names, split, seed,
                      neg_per_concept=4, max_imgs=None, bank_names=None, siblings=None):
    # `names` = concepts to probe; `bank_names` = full concept pool used for
    # distractors / negatives (so 4-way naming & reverse discriminate against the
    # whole set, and existence negatives come from all other concepts).
    bank_names = bank_names or names
    ev = UnderstandingEvaluator(model, tok, ntk, vitt, seed=seed)
    rng = random.Random(seed)
    per_concept = {}
    pool_names = sorted(set(names) | set(bank_names))
    all_imgs = {n: gather_concept_images(concepts_root, n, split) for n in pool_names}
    for name in names:
        pos = all_imgs.get(name, [])
        if max_imgs:
            pos = pos[:max_imgs]
        if not pos:
            continue
        neg_pool = [p for n2 in bank_names if n2 != name for p in all_imgs.get(n2, [])]
        negs = rng.sample(neg_pool, k=min(len(pos), len(neg_pool))) if neg_pool else []
        res = {
            "existence_bacc": ev.existence(name, pos, negs),
            "naming_4way": ev.naming_4way(name, pos, bank_names),
            "open_naming": ev.open_naming(name, pos),
        }
        if len(bank_names) >= 4 and neg_pool:
            res["reverse_4way"] = ev.reverse_4way(name, pos, neg_pool)
        sib = (siblings or {}).get(name)
        if sib:
            res["sibling"] = sib
            res["naming_2way_sibling"] = ev.naming_2way_sibling(name, pos, sib)
        per_concept[name] = res
        print(f"  [und] {name}: {res}", flush=True)
    return per_concept


def run_generation(inf, dino, concepts_root, names, split, n_gen, seed,
                   ref_per_concept=None, bank_names=None, siblings=None, clip=None,
                   coarse_bank=None):
    # 24-way retrieval: bank spans `bank_names` (all concepts), we only generate
    # for `names` (the injected group).
    bank_names = bank_names or names
    gev = GenerationEvaluator(inf, dino)
    ref_names, protos = gev.build_reference_bank(concepts_root, bank_names, split=split,
                                                 per_concept=ref_per_concept)
    extra = {}
    if clip is not None:
        gev_c = GenerationEvaluator(inf, clip)
        cn, cp = gev_c.build_reference_bank(concepts_root, bank_names, split=split,
                                            per_concept=ref_per_concept)
        extra["clip"] = (clip, cn, cp)
    # The matched control for the fine-grained bank: SAME width, SAME encoder, SAME generated
    # images, and the only difference is that no distractor shares the target's category. Without
    # it, a lower fine-grained score could just mean these particular assets are harder to draw,
    # and the comparison would say nothing about the category shortcut. Built per target, since the
    # target itself has to be in its own bank.
    coarse_cache = {}
    if coarse_bank:
        # Embed the union ONCE and index subsets out of it. Rebuilding a 24-concept bank per target
        # re-embeds the same reference images eight times over, which is what put this eval into
        # OOM alongside the DINO and CLIP banks it already holds.
        pool = sorted(set(coarse_bank) | set(names))
        pn, pp = gev.build_reference_bank(concepts_root, pool, split=split,
                                          per_concept=ref_per_concept)
        idx = {n: i for i, n in enumerate(pn)}
        for n in names:
            drop = {n, (siblings or {}).get(n)}
            cb = [n] + [b for b in coarse_bank if b not in drop][:len(bank_names) - 1]
            cb = [c for c in cb if c in idx]
            coarse_cache[n] = (cb, pp[[idx[c] for c in cb]])
    per_concept = {}
    for name in names:
        eb = dict(extra)
        if name in coarse_cache:
            cn2, cp2 = coarse_cache[name]
            eb["coarse"] = (dino, cn2, cp2)
        res = gev.eval_name(name, ref_names, protos, n_gen=n_gen, seed=seed,
                            sibling=(siblings or {}).get(name), extra_banks=eb)
        per_concept[name] = res
        print(f"  [gen] {name}: top1={res['top1_hit_rate']} sim={res['mean_sim_correct']:.3f} "
              f"chance={res.get('chance'):.3f}"
              + (f" pair2={res['pair2_acc']:.3f}" if "pair2_acc" in res else "")
              + (f" top1_clip={res['top1_clip']:.3f}" if "top1_clip" in res else "")
              + (f" top1_coarse={res['top1_coarse']:.3f}" if "top1_coarse" in res else ""),
              flush=True)
    return per_concept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--concepts_root", default="data/concepts")
    ap.add_argument("--names", nargs="+", required=True, help="concepts to probe")
    ap.add_argument("--bank_names", nargs="+", default=None,
                    help="full concept pool for retrieval bank / und distractors (default=names)")
    ap.add_argument("--sides", nargs="+", default=["und", "gen"], choices=["und", "gen"])
    ap.add_argument("--split", default="held")
    ap.add_argument("--n_gen", type=int, default=16)
    ap.add_argument("--max_und_imgs", type=int, default=10)
    ap.add_argument("--dino_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--siblings", nargs="+", default=None,
                    help="name:sibling pairs (same Objaverse category); enables the "
                         "instance-level metrics that a category shortcut cannot pass")
    ap.add_argument("--clip_path", default=None,
                    help="second image encoder for identity, independent of DINOv2")
    ap.add_argument("--coarse_bank", nargs="+", default=None,
                    help="pool of DISTINCT-category concepts; the same generations are additionally "
                         "scored against a bank of the same width drawn from it, so the effect of "
                         "having a same-category distractor is measured against a matched control")
    ap.add_argument("--ablate_blocks", nargs="+", type=int, default=None,
                    help="decoder blocks made pass-through at inference (downstream-computation "
                         "ablation); applied on top of whatever the lora_dir installs")
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)

    siblings = None
    if args.siblings:
        siblings = dict(s.split(":", 1) for s in args.siblings)

    ablator = None
    if args.ablate_blocks:
        from src.eval.block_ablate import BlockAblator
        # after the loader, so the injector's hooks are registered first and its edit survives
        ablator = BlockAblator(model, args.ablate_blocks)
        print(f"[eval] blocks made identity: {ablator.idxs}", flush=True)

    result = {"lora_dir": args.lora_dir, "names": args.names, "split": args.split,
              "sides": args.sides, "understanding": {}, "generation": {},
              "ablated_blocks": ablator.idxs if ablator else []}

    if "und" in args.sides:
        print("[eval] understanding side ...", flush=True)
        result["understanding"] = run_understanding(
            model, tok, ntk, vitt, args.concepts_root, args.names, args.split,
            args.seed, max_imgs=args.max_und_imgs, bank_names=args.bank_names,
            siblings=siblings)

    if "gen" in args.sides:
        print("[eval] generation side ...", flush=True)
        inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
        dino = DinoEmbedder(args.dino_path, device=device)
        clip = None
        if args.clip_path:
            from src.eval.eval_generation import ClipEmbedder
            clip = ClipEmbedder(args.clip_path, device=device)
        result["generation"] = run_generation(
            inf, dino, args.concepts_root, args.names, args.split, args.n_gen, args.seed,
            bank_names=args.bank_names, siblings=siblings, clip=clip,
            coarse_bank=args.coarse_bank)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
