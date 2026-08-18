# Measure Show-o2-1.5B's functional parameter-sharing degree (RQ5 spectrum x-axis).
# Show-o2 runs ONE Qwen2.5 transformer over an interleaved text+image sequence for both
# directions, but keeps dual-path image projections and a flow-matching generation head.
#
# Usage (cwd = show-o2 dir):
#   python inject/trace_showo2.py --gpu 0 --out .../results/sharing/showo2.json
import os
import argparse
import importlib.util as ilu
import sys

import torch

UC = os.environ.get("UMM_REPO", "..")
sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _load(name, path):
    """Load by absolute path: the show-o2 dir has its own `src`-like packages."""
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = _load("param_trace", f"{UC}/src/analysis/param_trace.py")

from inject.loader import build_showo2                                   # noqa: E402
from inject.data import (GenDataset, UndDataset, collate, make_transport,  # noqa: E402
                         build_gen_kwargs, build_und_kwargs)

VARIANTS = {
    # the Wan2.1 VAE is returned separately from build_showo2 and is not part of `model`,
    # so the pixel codec is already outside the trace -> "all" and "nocodec" coincide.
    "all": {},
    "nocodec": {},
    "backbone": {"include": [r"^showo\."]},  # shared Qwen2.5 transformer
}

NAMES = ["snorfin", "vekkle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--out", default=f"{UC}/results/sharing/showo2.json")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    model, vae_model, tok, cfg = build_showo2(device=device)
    cfg.device, cfg.dtype = device, next(model.parameters()).dtype
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    def batch_and_loss(direction):
        if direction == "gen":
            ds = GenDataset(NAMES, tok, cfg, max_imgs=2, seed=0)
            b = collate([ds[i] for i in range(args.batch_size)])
            transport = make_transport(cfg)
            # VAE encode + transport plan happen in the kwargs builder, i.e. OUTSIDE the traced
            # model forward, so the frozen pixel codec is not attributed to either direction.
            kw = build_gen_kwargs(b, model, vae_model, transport, cfg)
        else:
            ds = UndDataset(NAMES, tok, cfg, max_imgs=2, seed=0)
            b = collate([ds[i] for i in range(args.batch_size)])
            kw = build_und_kwargs(b, model, vae_model, cfg)
        return lambda: model(**kw)[1]

    hooks, grads, both, skipped = pt.trace_both(model, batch_and_loss)

    report = pt.summarize(
        "showo2", {"both": (both["und"], both["gen"]),
                   "hook": (hooks["und"], hooks["gen"]),
                   "grad": (grads["und"], grads["gen"])}, VARIANTS,
        notes="Show-o2-1.5B. One shared Qwen2.5 transformer over interleaved text+image tokens "
              "for both directions, with dual-path image projections and a flow-matching "
              "generation head. Wan2.1 VAE is external to `model`. One real batch per direction.")
    report["n_invoked_but_empty"] = {d: len(skipped[d]) for d in skipped}
    pt.write(report, args.out)


if __name__ == "__main__":
    main()
