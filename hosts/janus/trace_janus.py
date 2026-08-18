# Measure Janus-Pro-1B's functional parameter-sharing degree (RQ5 spectrum x-axis).
# Janus is the pivotal point of the spectrum: 1.5B-class like Show-o2/Harmon, but with BAGEL-style
# DECOUPLED per-task image encoders over a single shared LLM — so it separates the sharing-degree
# effect from the model-scale confound.
#
# Usage (cwd = Janus repo root):
#   python inject/trace_janus.py --gpu 0 --out .../results/sharing/janus.json
import os
import argparse
import importlib.util as ilu
import sys

import torch

UC = os.environ.get("UMM_REPO", "..")
sys.path.insert(0, os.environ.get("HOST_REPO",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _load(name, path):
    """Load a module by absolute path: the Janus repo root shadows some package names."""
    spec = ilu.spec_from_file_location(name, path)
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = _load("param_trace", f"{UC}/src/analysis/param_trace.py")

from inject.loader import build_janus                                    # noqa: E402
from inject.data import (GenDataset, UndDataset, collate_gen,            # noqa: E402
                         collate_und, gen_step_loss, und_step_loss)

VARIANTS = {
    "all": {},
    # gen_vision_model is the frozen LlamaGen VQ pixel codec (encoder/decoder/quantiser).
    # gen_embed / gen_aligner / gen_head are the model's own generation head -> kept.
    "nocodec": {"exclude": [r"^gen_vision_model\."]},
    "backbone": {"include": [r"^language_model\."]},
}

NAMES = ["snorfin", "vekkle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--out", default=f"{UC}/results/sharing/janus.json")
    args = ap.parse_args()
    device = f"cuda:{args.gpu}"

    model, proc, tok = build_janus(device=device)
    dtype = next(model.parameters()).dtype
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    pad_id = proc.pad_id if proc.pad_id is not None else tok.eos_token_id

    def batch_and_loss(direction):
        if direction == "gen":
            ds = GenDataset(NAMES, proc, tok, max_imgs=2, seed=0)
            b = collate_gen([ds[i] for i in range(args.batch_size)], pad_id)
            return lambda: gen_step_loss(model, b, device, dtype)
        ds = UndDataset(NAMES, proc, tok, max_imgs=2, seed=0)
        b = collate_und([ds[i] for i in range(args.batch_size)], pad_id)
        return lambda: und_step_loss(model, b, device, dtype)

    hooks, grads, both, skipped = pt.trace_both(model, batch_and_loss)

    report = pt.summarize(
        "janus", {"both": (both["und"], both["gen"]),
                  "hook": (hooks["und"], hooks["gen"]),
                  "grad": (grads["und"], grads["gen"])}, VARIANTS,
        notes="Janus-Pro-1B. Decoupled encoders (SigLIP vision_model+aligner for understanding; "
              "LlamaGen VQ gen_vision_model + gen_aligner/gen_embed/gen_head for generation) over "
              "ONE shared LlamaForCausalLM. One real training batch per direction.")
    report["n_invoked_but_empty"] = {d: len(skipped[d]) for d in skipped}
    pt.write(report, args.out)


if __name__ == "__main__":
    main()
