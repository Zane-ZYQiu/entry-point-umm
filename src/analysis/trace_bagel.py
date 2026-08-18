# Measure BAGEL-7B-MoT's functional parameter-sharing degree (RQ5 spectrum x-axis).
#
# Builds the FULL unified model (both branches present, as at evaluation time) and runs one real
# packed training batch per direction, recording which parameter-owning modules participate.
#
# The interesting case: BAGEL's MoT duplicates q/k/v/o + MLP into an understanding/text expert and
# a generation expert, which a config-level reading would call "0% shared". But a text->image step
# still routes the CAPTION tokens through the text expert, so that expert is exercised by BOTH
# directions — and RQ4 identified it as the carrier of transfer. This script quantifies that.
#
# Usage: python -m src.analysis.trace_bagel --gpu 0 \
#          --gen_meta data/exp/runs/g0_gen/build_meta.json \
#          --und_meta data/exp/runs/g0_und/build_meta.json
import argparse
import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.analysis import param_trace as pt                      # noqa: E402
from src.model_loader import load_bagel_for_training            # noqa: E402
from src.train.lora_finetune import (register_concept_dataset,  # noqa: E402
                                     build_packed_loader, move_batch)

VARIANTS = {
    # everything that participates. BAGEL's VAE is a separate module (not inside `model`), so the
    # pixel codec is already excluded here -> "all" and "nocodec" coincide for this arch.
    "all": {},
    "nocodec": {},
    # the sequence model: both MoT experts live inside language_model.*
    "backbone": {"include": [r"^language_model\."]},
}


def make_batch(direction, meta_path, args, tokenizer, new_token_ids, device):
    with open(meta_path) as f:
        build_meta = json.load(f)
    dargs = types.SimpleNamespace(
        gen_max_size=args.gen_max_size, gen_min_size=args.gen_min_size,
        text_cond_dropout=0.0, expected_num_tokens=args.expected_num_tokens,
        max_num_tokens=args.max_num_tokens)
    grouped = register_concept_dataset(direction, build_meta, args.seed, dargs)
    dataset = build_packed_loader(direction, grouped, tokenizer, new_token_ids, dargs, args.seed)
    data = next(iter(dataset))
    data.pop("batch_data_indexes", None)
    data.pop("ce_loss_weights", None)
    data = move_batch(data, device)
    # keep MoT routing on the empty-tensor path rather than None for homogeneous batches
    if "packed_vae_token_indexes" not in data:
        data["packed_vae_token_indexes"] = torch.empty(0, dtype=torch.long, device=device)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gen_meta", default="data/exp/runs/g0_gen/build_meta.json")
    ap.add_argument("--und_meta", default="data/exp/runs/g0_und/build_meta.json")
    # small packed batch: the gradient pass needs grads for ALL ~15B params (~30GB in bf16 on top
    # of the ~30GB of weights), so keep activations modest.
    ap.add_argument("--expected_num_tokens", type=int, default=1024)
    ap.add_argument("--max_num_tokens", type=int, default=2048)
    ap.add_argument("--gen_max_size", type=int, default=512)
    ap.add_argument("--gen_min_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sharing/bagel.json")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    # FULL model: both branches built, exactly as at evaluation time.
    model, vae_model, tokenizer, new_token_ids, _, _ = load_bagel_for_training(
        device=device, visual_gen=True, visual_und=True)
    # train() is REQUIRED, not incidental: Qwen2ForCausalLM.forward dispatches on self.training,
    # and only forward_train accepts the packed-sequence training signature. We want the training
    # forward anyway — that is the pathway whose parameter usage the spectrum is about.
    model.train()
    for p in model.parameters():
        p.requires_grad = False

    batches = {
        "gen": make_batch("gen", args.gen_meta, args, tokenizer, new_token_ids, device),
        "und": make_batch("und", args.und_meta, args, tokenizer, new_token_ids, device),
    }
    # the VAE runs frozen/no_grad in training too; encode outside the traced forward so the
    # pixel codec is not attributed to the generation pathway
    with torch.no_grad():
        b = batches["gen"]
        if "padded_images" in b:
            b["padded_latent"] = vae_model.encode(b.pop("padded_images"))

    def make_loss(direction):
        """Forward the packed batch for `direction`, gating the branch flags to that direction.

        Bagel.forward keys its ViT and VAE-latent blocks off config.visual_und / visual_gen, and a
        homogeneous batch carries only one branch's tensors — so the full model must be told which
        branch this batch exercises (the main experiment achieved the same thing by building a
        direction-specific model). This is also semantically exactly right: a VLM step does not
        touch the latent branch, and a T2I step does not touch the ViT branch.
        """
        def run():
            model.config.visual_gen = (direction == "gen")
            model.config.visual_und = (direction == "und")
            try:
                out = model(**batches[direction])
            finally:
                model.config.visual_gen = True
                model.config.visual_und = True
            loss = torch.zeros((), device=device)
            ce = out.get("ce", None)
            if ce is not None:
                loss = loss + ce.sum() / max(1, len(batches[direction]["ce_loss_indexes"]))
            mse = out.get("mse", None)
            if mse is not None:
                loss = loss + mse.mean(dim=-1).sum() / max(1, len(batches[direction]["mse_loss_indexes"]))
            return loss
        return run

    hooks, grads, both, skipped = pt.trace_both(
        model, make_loss, amp_dtype=torch.bfloat16)

    report = pt.summarize(
        "bagel", {"both": (both["und"], both["gen"]),
                  "hook": (hooks["und"], hooks["gen"]),
                  "grad": (grads["und"], grads["gen"])}, VARIANTS,
        notes="BAGEL-7B-MoT. Full model, both branches built. One real packed training batch per "
              "direction (T2I flow-matching batch vs VLM SFT batch). MoT invokes BOTH experts on "
              "every layer call, so the empty-input guard is what separates the experts; the "
              "invoked-but-empty module list is recorded below. VAE encode runs outside the "
              "traced forward (frozen pixel codec, as in training).")
    report["invoked_but_empty"] = {d: skipped[d][:40] for d in skipped}
    report["n_invoked_but_empty"] = {d: len(skipped[d]) for d in skipped}
    report["expected_num_tokens"] = args.expected_num_tokens
    pt.write(report, args.out)


if __name__ == "__main__":
    main()
