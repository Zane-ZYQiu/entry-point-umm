# D3-4: lean single-GPU LoRA fine-tuner for BAGEL with a single-task loss switch
# and MoT LoRA placement (RQ4). Reuses BAGEL's native packing + datasets unchanged.
#
# Directions (proposal 3.2):
#   gen   G-inject : (caption -> image), rectified-flow MSE loss only, model built
#                    with visual_und=False so no LM/CE loss touches the text side.
#   und   U-inject : (image -> caption/QA), LM CE loss only, visual_gen=False so the
#                    generation expert receives no tokens / no loss.
#   text  C2       : (pseudo-name <-> text) text-only, isolates a language shortcut.
#
# LoRA is attached to the shared language_model; `--placement` selects which MoT
# expert(s) it adapts (gen / und / both / attn / ...), the mechanism lever for RQ4.
#
# Example:
#   python -m src.train.lora_finetune --direction gen --build_meta data/runs/g0/build_meta.json \
#       --placement both --rank 32 --lr 1e-4 --epochs 2 --out_dir checkpoints/g0_both --gpu 0

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_training, DEFAULT_MODEL_PATH, MAX_LATENT_SIZE  # noqa
from src.train.lora_utils import (get_lora_target_modules, summarize_targets,  # noqa
                                  build_lora_spec)

# BAGEL data machinery
import data.dataset_info as dataset_info  # noqa
from data.dataset_base import DataConfig, PackedDataset  # noqa

DIRECTION_FLAGS = {          # (visual_gen, visual_und)
    "gen": (True, False),
    "und": (False, True),
    "text": (False, False),
    # `joint` is the baseline a practitioner reaches for when they want a concept usable on both
    # sides: interleave generation and understanding batches so both losses are active. It is NOT
    # contamination-free (that is the point) and exists only as the method's strongest competitor.
    "joint": (True, True),
}
DIRECTION_GROUP = {"gen": "t2i_pretrain", "und": "vlm_sft", "text": "vlm_sft"}


def register_concept_dataset(direction, build_meta, seed, args):
    """Inject a runtime entry into the shared DATASET_INFO and return grouped cfg."""
    info = dataset_info.DATASET_INFO
    if direction == "joint":
        # both halves at equal weight; each half is the same data the single-direction runs use, so
        # a joint run at N steps sees ~N/2 steps' worth of each side.
        g_meta, u_meta = build_meta["_gen"], build_meta["_und"]
        gen_grouped = register_concept_dataset("gen", g_meta, seed, args)
        und_grouped = register_concept_dataset("und", u_meta, seed, args)
        gen_grouped["t2i_pretrain"]["weight"] = 0.5
        und_grouped["vlm_sft"]["weight"] = 0.5
        return {**gen_grouped, **und_grouped}
    if direction == "gen":
        parquet_dir = build_meta["parquet_dir"]
        info["t2i_pretrain"]["concept_gen"] = {
            "data_dir": parquet_dir, "num_files": 1,
            "num_total_samples": build_meta["n_images"],
        }
        grouped = {"t2i_pretrain": {
            "dataset_names": ["concept_gen"],
            "image_transform_args": {"image_stride": 16,
                                     "max_image_size": args.gen_max_size,
                                     "min_image_size": args.gen_min_size},
            "is_mandatory": True, "num_used_data": [1], "weight": 1.0,
        }}
    else:  # und / text share the vlm loader
        item = "concept_und" if direction == "und" else "concept_text"
        info["vlm_sft"][item] = {
            "data_dir": build_meta["image_dir"],
            "jsonl_path": build_meta["jsonl_path"],
            "num_total_samples": build_meta["n_lines"],
        }
        grouped = {"vlm_sft": {
            "dataset_names": [item],
            "image_transform_args": {"image_stride": 14, "max_image_size": 980,
                                     "min_image_size": 378, "max_pixels": 2_007_040},
            "frame_sampler_args": {"max_num_frames": 12, "min_num_frames": 8},
            "is_mandatory": True, "shuffle_lines": True, "shuffle_seed": seed,
            "num_used_data": [max(1, build_meta["n_lines"])], "weight": 1.0,
        }}
    return grouped


def build_packed_loader(direction, grouped, tokenizer, new_token_ids, args, seed):
    data_config = DataConfig(
        grouped_datasets=grouped,
        text_cond_dropout_prob=args.text_cond_dropout,
        vit_cond_dropout_prob=0.0,
        vae_cond_dropout_prob=0.0,
        vae_image_downsample=16,
        max_latent_size=MAX_LATENT_SIZE,
        vit_patch_size=14,
        max_num_patch_per_side=70,
    )
    dataset = PackedDataset(
        data_config, tokenizer=tokenizer, special_tokens=new_token_ids,
        local_rank=0, world_size=1, num_workers=1,
        expected_num_tokens=args.expected_num_tokens,
        max_num_tokens_per_sample=16384,
        max_num_tokens=args.max_num_tokens,
        prefer_buffer_before=args.expected_num_tokens,
        max_buffer_size=50, interpolate_pos=False, use_flex=False,
        data_status=None,
    )
    dataset.set_epoch(seed)
    return dataset


def move_batch(data, device):
    out = {}
    for k, v in data.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif k == "nested_attention_masks":
            out[k] = [m.to(device) for m in v]
        else:
            out[k] = v
    return out


def attach_lora(model, placement, rank, alpha, dropout, rank_und=None, rank_gen=None,
                layers=None):
    from peft import LoraConfig, inject_adapter_in_model
    targets, r0, a0, rp, ap = build_lora_spec(model.language_model, placement, rank, alpha,
                                              rank_und=rank_und, rank_gen=rank_gen, layers=layers)
    lora_cfg = LoraConfig(
        r=r0, lora_alpha=a0, lora_dropout=dropout, bias="none",
        target_modules=targets, task_type=None, rank_pattern=rp, alpha_pattern=ap,
    )
    inject_adapter_in_model(lora_cfg, model.language_model)
    # freeze everything except LoRA params
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_" in n)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return targets, n_train, n_total


def attach_embed_only(model):
    """C4 control: freeze ALL weights, train ONLY the input token embeddings
    (rank-0 textual inversion). Tests whether cross-task transfer is just shared-
    vocabulary grounding rather than capability transfer."""
    for p in model.parameters():
        p.requires_grad = False
    emb = model.language_model.get_input_embeddings().weight
    emb.requires_grad = True
    n_train = emb.numel()
    n_total = sum(p.numel() for p in model.parameters())
    return [], n_train, n_total


def save_lora(model, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    if meta.get("train_mode") == "hidden":
        pass          # the only trainable tensor is the injector's delta, saved by save_hidden
    elif meta.get("train_mode") == "embed":
        # save only the input embedding matrix (the sole trainable tensor)
        emb = model.language_model.get_input_embeddings().weight.detach().cpu()
        torch.save({"embed_tokens.weight": emb}, os.path.join(out_dir, "embed_state.pt"))
    else:
        lora_state = {k: v.detach().cpu() for k, v in model.language_model.state_dict().items()
                      if "lora_" in k}
        torch.save(lora_state, os.path.join(out_dir, "lora_state.pt"))
    with open(os.path.join(out_dir, "lora_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", choices=["gen", "und", "text", "joint"], required=True)
    ap.add_argument("--build_meta", required=True, help="build_meta.json from build_datasets")
    ap.add_argument("--build_meta_und", default=None,
                    help="second build_meta, required for --direction joint (the und half; "
                         "--build_meta then supplies the gen half)")
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--placement", default="both",
                    help="LoRA placement: gen/und/both/attn/attn_gen/attn_und/mlp/ffn_gen/ffn_und")
    ap.add_argument("--train_mode", default="lora", choices=["lora", "embed", "hidden"],
                    help="'embed' = C4 control: freeze all, train only input token embeddings. "
                         "'hidden' = activation-only injection: freeze all, train ONE vector per "
                         "concept added to the residual stream at --hidden_layer (see hidden_ti.py)")
    ap.add_argument("--hidden_init", default="zero", choices=["zero", "address"],
                    help="'address' solves the anchoring objective in CLOSED FORM: set each "
                         "concept's vector to (image address - pooled name state) at the injection "
                         "site, so the name lands exactly on the address at any depth with no "
                         "optimisation. Combine with --max_steps -1 to skip training entirely.")
    ap.add_argument("--hidden_shuffle", action="store_true",
                    help="derangement placebo: give each concept ANOTHER concept's address, so the "
                         "patch has the same size and the same direction statistics but the wrong "
                         "content")
    ap.add_argument("--ablate_blocks", nargs="+", type=int, default=None,
                    help="decoder blocks made pass-through for this run, INCLUDING while the "
                         "anchor addresses are read (downstream-computation ablation)")
    ap.add_argument("--hidden_scale", type=float, default=1.0,
                    help="multiplier on the closed-form patch; 1.0 lands the name exactly on the "
                         "address direction, >1 overshoots it")
    ap.add_argument("--hidden_layer", type=int, default=14,
                    help="--train_mode hidden: where the per-concept vector enters. -2 = input "
                         "embeddings, -1 = after the final norm, 0..27 = that layer's output")
    ap.add_argument("--rank", type=int, default=32)
    # RQ6 constant-budget capacity allocation: split the SAME total adapter budget between the two
    # MoT experts (r_und + r_gen == rank). Given together, these override --placement.
    ap.add_argument("--lora_layers", default=None,
                    help="'a-b' (inclusive): put the adapter only on decoder blocks a..b, so the "
                         "trainable prefix is decoupled from --anchor_layer. Default: all blocks")
    ap.add_argument("--rank_und", type=int, default=-1)
    ap.add_argument("--rank_gen", type=int, default=-1)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max_steps", type=int, default=0, help="override; 0 = use epochs")
    ap.add_argument("--save_at", type=int, nargs="*", default=[],
                    help="also save the adapter after these steps, to <out_dir>/s<step>; the LR is "
                         "constant after warmup, so each is the same run stopped earlier")
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--text_cond_dropout", type=float, default=0.0)
    ap.add_argument("--expected_num_tokens", type=int, default=4096)
    ap.add_argument("--max_num_tokens", type=int, default=8192)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--init_lora", default=None,
                    help="warm-start from an existing adapter dir (same placement/rank). Used by "
                         "the hybrid recipe: cheap understanding-side injection first, then a "
                         "short generation-side polish continues from those weights.")
    # Semantic Anchoring (see src/train/anchor.py). Off by default so every existing run is
    # bit-identical; --anchor_weight > 0 turns it on and forces the ViT pathway to be built.
    ap.add_argument("--anchor_weight", type=float, default=0.0)
    ap.add_argument("--anchor_layer", type=int, default=-1,
                    help="which decoder layer's residual stream to anchor in; -1 = final norm")
    ap.add_argument("--anchor_temp", type=float, default=0.07)
    ap.add_argument("--task_weight", type=float, default=1.0,
                    help="scale on the task loss (CE/MSE). --task_weight 0 --anchor_weight 1 is the "
                         "decisive ablation: if the anchor ALONE reproduces the gain, the injection "
                         "objective is doing no work and the story is not about transfer at all")
    ap.add_argument("--anchor_every", type=int, default=1,
                    help="apply the anchor term every N steps with weight x N, amortising its "
                         "extra backward pass; N=1 is every step")
    ap.add_argument("--anchor_images", default=None,
                    help="dir of reference images (defaults to the und build_meta's image_dir)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gen_max_size", type=int, default=512)
    ap.add_argument("--gen_min_size", type=int, default=256)
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()
    if args.lora_layers:
        a, _, b = args.lora_layers.partition("-")
        args.lora_layers = (int(a), int(b or a))
    else:
        args.lora_layers = None

    # torch.manual_seed alone is not enough: BAGEL's packing pipeline draws from Python's `random`
    # (conditioning dropout, buffer shuffling) and numpy, neither of which torch seeds. Two runs of
    # the same config could therefore diverge before a single gradient step. Seeding all three makes
    # the data stream reproducible; kernel-level nondeterminism in flash-attention's backward
    # remains, which is why §4.14 measures run-to-run spread rather than assuming it away.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    with open(args.build_meta) as f:
        build_meta = json.load(f)
    if args.direction == "joint":
        assert args.build_meta_und, "--direction joint needs --build_meta_und"
        with open(args.build_meta_und) as f:
            und_meta = json.load(f)
        build_meta = {"_gen": build_meta, "_und": und_meta,
                      "names": build_meta.get("names", []),
                      "n_images": build_meta.get("n_images", 100)}
    visual_gen, visual_und = DIRECTION_FLAGS[args.direction]
    if args.anchor_weight > 0:
        visual_und = True     # the anchor embeds reference images through the und pathway

    print(f"[train] direction={args.direction} placement={args.placement} "
          f"visual_gen={visual_gen} visual_und={visual_und}")
    model, vae_model, tokenizer, new_token_ids, vae_transform, vit_transform = \
        load_bagel_for_training(args.model_path, device=device,
                                visual_gen=visual_gen, visual_und=visual_und)

    if args.ablate_blocks:
        # Attached BEFORE the addresses are read, on purpose. The downstream-computation ablation
        # deletes blocks on either side of the injection site, and a patch solved on the intact
        # model is simply the wrong patch for the ablated one -- which would make the pre-window arm
        # fail for a reason that has nothing to do with where the deleted computation sat. Reading
        # v and t under the same ablation keeps every arm's edit the correct closed-form solution
        # for the model it is applied to, so the only thing differing across arms is the window.
        from src.eval.block_ablate import BlockAblator
        _abl = BlockAblator(model, args.ablate_blocks)
        print(f"[train] blocks made identity for BOTH the address read and the run: {_abl.idxs}",
              flush=True)

    injector = None
    if args.train_mode == "embed":
        targets, n_train, n_total = attach_embed_only(model)
        print(f"[train] EMBED-ONLY (C4): training input embeddings only | "
              f"trainable {n_train/1e6:.2f}M / {n_total/1e9:.2f}B ({100*n_train/n_total:.3f}%)")
    elif args.train_mode == "hidden":
        from src.train.hidden_ti import attach_hidden, describe
        names_h = build_meta.get("names") or (build_meta.get("_und") or {}).get("names")
        assert names_h, "--train_mode hidden needs the concept names in the build_meta"
        injector, n_train, n_total = attach_hidden(model, tokenizer, names_h,
                                                   args.hidden_layer, device, seed=args.seed)
        targets = []
        args.placement = f"hidden_L{args.hidden_layer}"
        print(f"[train] HIDDEN-ONLY: one vector per concept at {describe(args.hidden_layer)} | "
              f"trainable {n_train/1e3:.1f}K / {n_total/1e9:.2f}B ({100*n_train/n_total:.5f}%)")
    else:
        split = (args.rank_und >= 0 and args.rank_gen >= 0)
        if split:
            assert args.rank_und + args.rank_gen == args.rank, \
                f"capacity sweep must hold the budget fixed: {args.rank_und}+{args.rank_gen} != {args.rank}"
            args.placement = f"cap_u{args.rank_und}_g{args.rank_gen}"
        targets, n_train, n_total = attach_lora(
            model, args.placement, args.rank, args.alpha, args.dropout,
            rank_und=args.rank_und if split else None,
            rank_gen=args.rank_gen if split else None,
            layers=args.lora_layers)
        print(f"[train] LoRA on {len(targets)} modules | "
              f"trainable {n_train/1e6:.2f}M / {n_total/1e9:.2f}B ({100*n_train/n_total:.3f}%)")
        print(f"[train] target buckets: {summarize_targets(targets)}")

    if args.init_lora:
        # warm start. Loaded non-strictly: only the lora_* tensors are present in the file, and
        # the und-direction run leaves the generation-expert adapters at their init value, which
        # is exactly the state the generation-side polish phase should continue from.
        init_state = torch.load(os.path.join(args.init_lora, "lora_state.pt"), map_location="cpu")
        missing, unexpected = model.language_model.load_state_dict(init_state, strict=False)
        assert not unexpected, f"unexpected keys in --init_lora state: {unexpected[:4]}"
        print(f"[train] warm-started {len(init_state)} adapter tensors from {args.init_lora}")
    model = model.to(device)

    grouped = register_concept_dataset(args.direction, build_meta, args.seed, args)
    dataset = build_packed_loader(args.direction, grouped, tokenizer, new_token_ids, args, args.seed)
    data_iter = iter(dataset)

    # estimate steps from epochs: total images / (images per packed batch)
    n_units = build_meta.get("n_images", build_meta.get("n_lines", 100))
    approx_per_batch = max(1, args.expected_num_tokens // 1100)  # ~1100 tok / image sample
    steps_per_epoch = max(1, math.ceil(n_units / approx_per_batch))
    if args.max_steps < 0:
        total_steps = 0          # closed-form only: nothing to optimise
    else:
        total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
        total_steps = max(total_steps, args.warmup_steps + 5)
    print(f"[train] n_units={n_units} steps_per_epoch~{steps_per_epoch} total_steps={total_steps}")

    # the hidden-injection vectors live outside the model graph, so collect trainables once
    trainable = [p for p in model.parameters() if p.requires_grad]
    if injector is not None:
        trainable += list(injector.parameters())
    optim = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    anchor = None
    if args.anchor_weight > 0:
        from src.train.anchor import SemanticAnchor, save_addresses
        img_dir = args.anchor_images or (build_meta.get("_und") or build_meta).get("image_dir")
        assert img_dir, "--anchor_weight needs reference images: pass --anchor_images"
        names = build_meta.get("names") or (build_meta.get("_und") or {}).get("names")
        anchor = SemanticAnchor(model, tokenizer, new_token_ids, names, img_dir, vit_transform,
                                device, layer=args.anchor_layer, temp=args.anchor_temp,
                                seed=args.seed)
        # fit() runs while the adapter is still at its identity init, so the target addresses are
        # the PRETRAINED model's, not a moving target the adapter could trivially satisfy.
        anchor.fit()
        save_addresses(anchor, os.path.join(args.out_dir, "anchor_addresses.pt"))
        print(f"[train] semantic anchor: {len(names)} addresses from {img_dir} "
              f"(layer={args.anchor_layer}, w={args.anchor_weight})", flush=True)
        if injector is not None and args.hidden_init == "address":
            assert args.anchor_layer == injector.layer, \
                "the closed-form patch only makes sense when the objective is read where the " \
                "vector is injected (the embedding endpoint therefore has to be learned)"
            # The MINIMAL edit that satisfies the objective, and nothing more. Naively setting the
            # name's state to the image address also transfers the modality offset and the
            # magnitude -- neither of which the centred-cosine InfoNCE asks for -- and a patch that
            # large simply breaks the forward pass (it drives the model to answer nonsense). So
            # keep the text side's own mean and its own deviation norm, and rotate only the
            # direction of the deviation onto the address. That is exactly the component the loss
            # constrains, so the objective is satisfied while every unconstrained degree of
            # freedom is left where the pretrained model put it.
            t = anchor.mean_name_embeddings().float()
            v = anchor.v.float()
            if args.hidden_shuffle:
                # placebo: identical magnitudes and identical direction statistics, wrong pairing.
                # Without this, "editing early layers changes the output" would explain the sweep
                # just as well as "the address is what got written".
                perm = torch.randperm(v.shape[0], generator=torch.Generator().manual_seed(args.seed))
                while (perm == torch.arange(v.shape[0])).any():
                    perm = torch.randperm(v.shape[0],
                                          generator=torch.Generator().manual_seed(int(perm.sum())))
                v = v[perm.to(v.device)]
                print(f"[train] SHUFFLED addresses (placebo): {perm.tolist()}", flush=True)
            tc, vc = t - t.mean(0, keepdim=True), v - v.mean(0, keepdim=True)
            tgt = t.mean(0, keepdim=True) + tc.norm(dim=-1, keepdim=True) * \
                torch.nn.functional.normalize(vc, dim=-1)
            with torch.no_grad():
                injector.delta.copy_((tgt - t).to(injector.delta.dtype) * args.hidden_scale)
            print(f"[train] closed-form patch (scale {args.hidden_scale}): "
                  f"|delta|={injector.delta.norm(dim=-1).mean():.1f} vs "
                  f"|name state|={t.norm(dim=-1).mean():.1f}, "
                  f"|deviation|={tc.norm(dim=-1).mean():.1f} at layer {args.anchor_layer}",
                  flush=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                print(f"[train] anchor loss after patch: {anchor.loss().item():.4f} "
                      f"(chance = {math.log(len(names)):.4f})", flush=True)

    model.train()
    empty_idx = torch.empty(0, dtype=torch.long, device=device)
    running = {"ce": 0.0, "mse": 0.0, "anc": 0.0, "n": 0}
    # cost accounting for the method's compute-vs-quality comparison: wall-clock is measured from
    # the first step (excluding the one-off model load, which both directions pay identically) and
    # peak memory is reset here so it reflects training, not loading.
    torch.cuda.reset_peak_memory_stats(device)
    t_train0 = time.time()

    def run_meta(steps, seconds):
        return _run_meta(args, build_meta, targets, n_train, device, steps, seconds)
    for step in range(total_steps):
        data = next(data_iter)
        data.pop("batch_data_indexes", None)
        data.pop("ce_loss_weights", None)
        data = move_batch(data, device)
        # ensure the generation-expert index tensor is EMPTY (not None) so the MoT
        # routing never hits `packed_sequence[None]` on homogeneous und/text batches.
        if "packed_vae_token_indexes" not in data:
            data["packed_vae_token_indexes"] = empty_idx

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            # a joint batch may happen to contain no generation sample at all, in which case the
            # collator emits no `padded_images` -- encoding must be conditional on the key, not on
            # the direction flag.
            if visual_gen and data.get("padded_images") is not None:
                with torch.no_grad():
                    data["padded_latent"] = vae_model.encode(data.pop("padded_images"))
            loss_dict = model(**data)

        loss = torch.zeros((), device=device)
        ce = loss_dict.get("ce", None)
        if ce is not None:
            n_ce = max(1, len(data["ce_loss_indexes"]))
            ce = ce.sum() / n_ce
            loss = loss + args.task_weight * ce
            running["ce"] += ce.item()
        mse = loss_dict.get("mse", None)
        if mse is not None:
            n_mse = max(1, len(data["mse_loss_indexes"]))
            mse = mse.mean(dim=-1).sum() / n_mse
            loss = loss + args.task_weight * mse
            running["mse"] += mse.item()
        if anchor is not None and step % args.anchor_every == 0:
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                anc = anchor.loss()
            loss = loss + args.anchor_weight * args.anchor_every * anc
            running["anc"] += anc.item()
        running["n"] += 1

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optim.step()
        sched.step()

        if (step + 1) % args.log_every == 0 or step == total_steps - 1:
            n = max(1, running["n"])
            print(f"[train] step {step+1}/{total_steps} "
                  f"ce={running['ce']/n:.4f} mse={running['mse']/n:.4f} "
                  f"anc={running['anc']/n:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
            running = {"ce": 0.0, "mse": 0.0, "anc": 0.0, "n": 0}

        if step + 1 in args.save_at and step + 1 < total_steps:
            sub = os.path.join(args.out_dir, f"s{step + 1}")
            save_lora(model, sub, run_meta(step + 1, time.time() - t_train0))
            print(f"[train] saved intermediate adapter -> {sub}", flush=True)

    train_seconds = time.time() - t_train0
    meta = run_meta(total_steps, train_seconds)
    print(f"[train] cost: {train_seconds:.0f}s total, "
          f"{train_seconds/max(1,total_steps):.3f}s/step, "
          f"peak {torch.cuda.max_memory_allocated(device)/1e9:.1f}GB", flush=True)
    save_lora(model, args.out_dir, meta)
    if injector is not None:
        from src.train.hidden_ti import save_hidden, dump_meta
        save_hidden(injector, args.out_dir)
        dump_meta(injector, os.path.join(args.out_dir, "hidden_meta.json"))
    print(f"[train] saved LoRA -> {args.out_dir}")


def _run_meta(args, build_meta, targets, n_train, device, total_steps, train_seconds):
    return {"direction": args.direction, "placement": args.placement, "rank": args.rank,
            "rank_und": args.rank_und, "rank_gen": args.rank_gen,
            "lora_layers": list(args.lora_layers) if args.lora_layers else None,
            "alpha": args.alpha, "lr": args.lr, "total_steps": total_steps,
            "train_mode": args.train_mode, "init_lora": args.init_lora,
            "hidden_layer": args.hidden_layer if args.train_mode == "hidden" else None,
            "anchor_weight": args.anchor_weight, "anchor_layer": args.anchor_layer,
            "anchor_temp": args.anchor_temp, "anchor_every": args.anchor_every,
            "task_weight": args.task_weight,
            "names": build_meta.get("names", []), "targets_n": len(targets),
            "target_buckets": summarize_targets(targets),
            "cost": {"train_seconds": train_seconds,
                     "sec_per_step": train_seconds / max(1, total_steps),
                     "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                     "trainable_params": n_train,
                     "expected_num_tokens": args.expected_num_tokens}}


if __name__ == "__main__":
    main()
