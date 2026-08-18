# Single-direction LoRA injection trainer for Show-o2-1.5B.
# CLI mirrors Harmon/inject/train.py.
#   python inject/train.py --direction gen --names snorfin vekkle ... \
#       --placement llm --rank 32 --alpha 64 --lr 1e-4 --epochs 8 --batch_size 4 \
#       --out_dir ckpt/showo2_g0_gen --gpu 0
#
# The loss switch is built into Showo2Qwen2_5.forward (models/modeling_showo2_qwen2_5.py:396-407):
#   gen  -> image_labels set, text_labels=None  => returns (logits, loss_flow)
#   und  -> text_labels set,  image_labels=None => returns (logits, loss_ntp)
# so each step returns exactly ONE loss; we take model(**kwargs)[1].
import os
import argparse
import sys
import time

import torch

sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from inject.loader import build_showo2, attach_lora, save_lora   # noqa: E402
from inject.data import (GenDataset, UndDataset, collate, make_transport,   # noqa: E402
                         build_gen_kwargs, build_und_kwargs)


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

    # No gradient checkpointing: Show-o2's default (it's only enabled via
    # _set_gradient_checkpointing). LoRA sits inside showo.model.layers.*, so the loss
    # always has a grad_fn through the frozen embed/encoder inputs; nothing to disable.
    model, vae_model, tok, cfg = build_showo2(device=dev)
    cfg.device, cfg.dtype = dev, next(model.parameters()).dtype
    targets, n_train = attach_lora(model, args.placement, args.rank, args.alpha)
    print(f"[showo2-train] dir={args.direction} placement={args.placement} "
          f"{len(targets)} modules {n_train/1e6:.2f}M trainable", flush=True)
    model.train()

    if args.direction == "gen":
        ds = GenDataset(args.names, tok, cfg, max_imgs=args.max_imgs, seed=args.seed)
        transport = make_transport(cfg)
        build_kwargs = lambda b: build_gen_kwargs(b, model, vae_model, transport, cfg)
    else:
        ds = UndDataset(args.names, tok, cfg, max_imgs=args.max_imgs, seed=args.seed)
        build_kwargs = lambda b: build_und_kwargs(b, model, vae_model, cfg)

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=args.num_workers, drop_last=True)
    total_steps = int(len(loader) * args.epochs)
    print(f"[showo2-train] {len(ds)} samples, {len(loader)} steps/epoch, total {total_steps}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    def lr_at(step):
        return step / max(1, args.warmup) if step < args.warmup else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    step = 0
    t0 = time.time()
    while step < total_steps:
        for batch in loader:
            kwargs = build_kwargs(batch)
            out = model(**kwargs)
            loss = out[1]                 # gen -> loss_flow, und -> loss_ntp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip)
            opt.step(); sched.step()
            step += 1
            if step % args.log_every == 0:
                print(f"[showo2-train] step {step}/{total_steps} loss={loss.item():.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)", flush=True)
            if step >= total_steps:
                break

    meta = {"direction": args.direction, "placement": args.placement, "rank": args.rank,
            "alpha": args.alpha, "lr": args.lr, "names": args.names, "total_steps": total_steps,
            "n_targets": len(targets)}
    save_lora(model, args.out_dir, meta)
    print(f"[showo2-train] saved LoRA -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
