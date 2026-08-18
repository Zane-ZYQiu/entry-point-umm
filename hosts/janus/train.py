# Single-direction LoRA injection trainer for Janus-Pro-1B.
# CLI mirrors Harmon/inject/train.py and Show-o/show-o2/inject/train.py.
#   python inject/train.py --direction gen --names brindolt clabbin ... \
#       --placement llm --rank 32 --alpha 64 --lr 1e-4 --epochs 8 --batch_size 4 \
#       --out_dir ckpt/janus_g0_gen --gpu 0
#
# The loss switch (data.gen_step_loss / data.und_step_loss):
#   gen  -> CE over the 16384-way VQ codebook via gen_head       (text2image)
#   und  -> LM cross-entropy over the answer tokens via lm_head   (image2text)
# so each step returns exactly ONE scalar loss; LoRA sits inside language_model.model.layers.*.
import os
import argparse
import sys
import time

import torch

sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from inject.loader import build_janus, attach_lora, save_lora            # noqa: E402
from inject.data import (GenDataset, UndDataset, collate_gen, collate_und,  # noqa: E402
                         gen_step_loss, und_step_loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", choices=["gen", "und"], required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--placement", default="llm")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_imgs", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = f"cuda:{args.gpu}"

    # No gradient checkpointing: Janus-Pro-1B is small.  LoRA lives inside
    # language_model.model.layers.*, so the loss always has a grad_fn through the frozen
    # embed/encoder inputs; there is nothing to checkpoint and reentrant checkpointing would
    # break the grad path (all checkpointed inputs are frozen).  (Harmon/Show-o2 note.)
    model, processor, tok = build_janus(device=dev)
    dtype = next(model.parameters()).dtype
    targets, n_train = attach_lora(model, args.placement, args.rank, args.alpha)
    print(f"[janus-train] dir={args.direction} placement={args.placement} "
          f"{len(targets)} modules {n_train/1e6:.2f}M trainable", flush=True)
    model.train()
    # Keep the FROZEN encoders in eval so their dropout/attn-dropout does not perturb the
    # (frozen) features feeding the shared LLM; only the LoRA-tuned LLM matters for the update.
    model.vision_model.eval()
    model.gen_vision_model.eval()

    # Janus has no processor-level pad token by default (tokenizer_config pad_token=null); the
    # VLChatProcessor tracks the real <｜▁pad▁｜> id via processor.pad_id (processing_vlm.py:207).
    pad_id = processor.pad_id if processor.pad_id is not None else tok.eos_token_id

    if args.direction == "gen":
        ds = GenDataset(args.names, processor, tok, max_imgs=args.max_imgs, seed=args.seed)
        collate = lambda b: collate_gen(b, pad_id)
        loss_fn = lambda b: gen_step_loss(model, b, dev, dtype)
    else:
        ds = UndDataset(args.names, processor, tok, max_imgs=args.max_imgs, seed=args.seed)
        collate = lambda b: collate_und(b, pad_id)
        loss_fn = lambda b: und_step_loss(model, b, dev, dtype)

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=args.num_workers, drop_last=True)
    total_steps = int(len(loader) * args.epochs)
    print(f"[janus-train] {len(ds)} samples, {len(loader)} steps/epoch, total {total_steps}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    def lr_at(step):
        return step / max(1, args.warmup) if step < args.warmup else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    step = 0
    t0 = time.time()
    while step < total_steps:
        for batch in loader:
            loss = loss_fn(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip)
            opt.step(); sched.step()
            step += 1
            if step % args.log_every == 0:
                print(f"[janus-train] step {step}/{total_steps} loss={loss.item():.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
            if step >= total_steps:
                break

    meta = {"direction": args.direction, "placement": args.placement, "rank": args.rank,
            "alpha": args.alpha, "lr": args.lr, "names": args.names, "total_steps": total_steps,
            "n_targets": len(targets)}
    save_lora(model, args.out_dir, meta)
    print(f"[janus-train] saved LoRA -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
