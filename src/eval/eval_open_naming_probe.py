# Why is open naming 0.00 — no symbolic mastery, or a real-category prior in the way?
#
# Our concepts are rendered from REAL Objaverse categories, so `brindolt` IS an elephant. The
# free-form probe in eval_understanding.open_naming asks "What is this object called?" and scores a
# substring match on the pseudo-word — it never records what the model actually said. So a 0.00
# is ambiguous between two very different readings:
#
#   (H-a) "no symbolic mastery": injection never made the pseudo-word available as a NAME.
#   (H-b) "prior in the way":    the pseudo-word did become available, but greedy decoding prefers
#                                the ordinary English word the model already knew ("elephant").
#
# H-b would substantially weaken the paper's "recognition without symbolic mastery" claim, so it
# has to be tested rather than assumed. Three probes, all on held-out images:
#
#   A  open_raw     the original question, but we KEEP the answer text, and count how often it
#                   contains the pseudo-word vs the true category word. Directly inspects H-b.
#   B  two_way      forced choice between exactly the pseudo-word and the true category word.
#                   Removes decoding preference and asks whether the pseudo-word is a contender.
#   C  open_banned  the original question with the true category word explicitly forbidden. If the
#                   pseudo-word appears once its competitor is removed, the name WAS available and
#                   was merely being outranked -> H-b.
#
# Every probe is run on the base model too, which is the essential control: the base model cannot
# produce a pseudo-word it has never been taught, so its rate is the floor for each probe.
#
#   python -m src.eval.eval_open_naming_probe --lora_dir data/exp/ckpt/g0_gen_both \
#       --names <g0...> --out results/controls/opennaming_ginject.json
import argparse
import json
import os
import re
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, DEFAULT_MODEL_PATH   # noqa: E402
from src.eval.eval_understanding import (UnderstandingEvaluator, _load,     # noqa: E402
                                         gather_concept_images)

CONCEPTS = os.path.join(REPO, "data", "concepts_real")


def clean_category(raw):
    """'army_tank' / 'alarm_clock(1)' -> a natural English noun phrase."""
    return raw.replace("_", " ").split("(")[0].strip()


def said(answer, word):
    """Whole-word-ish containment, so 'ax' does not match 'axes' by accident."""
    return re.search(r"(?<![a-z])" + re.escape(word.lower()) + r"(?![a-z])", answer.lower()) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None, help="omit for the base-model control")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--split", default="held")
    ap.add_argument("--max_imgs", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    namecat = json.load(open(os.path.join(CONCEPTS, "name_category.json")))
    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    ev = UnderstandingEvaluator(model, tok, ntk, vitt, seed=args.seed)

    per, samples = {}, []
    for name in args.names:
        cat = clean_category(namecat[name])
        imgs = gather_concept_images(CONCEPTS, name, args.split)[:args.max_imgs]
        if not imgs:
            continue
        rec = {"category": cat, "n": len(imgs),
               "open_says_pseudo": 0, "open_says_category": 0, "open_says_neither": 0,
               "two_way_pseudo": 0, "banned_says_pseudo": 0}
        for path in imgs:
            im = _load(path)

            # A — the original question, answer text retained
            a = ev._ask([im], "What is this object called? Answer with a single word.")
            p_hit, c_hit = said(a, name), said(a, cat)
            rec["open_says_pseudo"] += p_hit
            rec["open_says_category"] += c_hit
            rec["open_says_neither"] += (not p_hit and not c_hit)

            # B — forced choice, pseudo-word vs true category word. Order is fixed by concept
            # index parity so option position cannot systematically favour either word.
            flip = (args.names.index(name) % 2 == 1)
            o1, o2 = (cat, name) if flip else (name, cat)
            b = ev._ask([im], f"What is this object called? Answer exactly one of: "
                              f"\"{o1}\" or \"{o2}\".")
            # count as pseudo only if the pseudo-word is present and the category word is not
            rec["two_way_pseudo"] += (said(b, name) and not said(b, cat))

            # C — the same open question with the competitor removed
            c = ev._ask([im], f"What is this object called? Do not answer \"{cat}\". "
                              f"Answer with a single word.")
            rec["banned_says_pseudo"] += said(c, name)

            if len(samples) < 60:
                samples.append({"name": name, "category": cat, "image": os.path.basename(path),
                                "open": a, "two_way": b, "open_banned": c})

        n = rec["n"]
        for k in ("open_says_pseudo", "open_says_category", "open_says_neither",
                  "two_way_pseudo", "banned_says_pseudo"):
            rec[k + "_rate"] = rec[k] / n
        per[name] = rec
        print(f"  [probe] {name:10s} ({cat:12s}) open: pseudo={rec['open_says_pseudo_rate']:.2f} "
              f"category={rec['open_says_category_rate']:.2f} | 2way pseudo={rec['two_way_pseudo_rate']:.2f} "
              f"| banned pseudo={rec['banned_says_pseudo_rate']:.2f}", flush=True)

    def mean(k):
        return float(np.mean([v[k] for v in per.values()])) if per else float("nan")

    result = {
        "lora_dir": args.lora_dir, "names": args.names, "split": args.split,
        "open_says_pseudo": mean("open_says_pseudo_rate"),
        "open_says_category": mean("open_says_category_rate"),
        "open_says_neither": mean("open_says_neither_rate"),
        "two_way_pseudo": mean("two_way_pseudo_rate"),
        "banned_says_pseudo": mean("banned_says_pseudo_rate"),
        "per_concept": per, "samples": samples,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[probe] open pseudo={result['open_says_pseudo']:.3f} "
          f"open category={result['open_says_category']:.3f} "
          f"2way pseudo={result['two_way_pseudo']:.3f} "
          f"banned pseudo={result['banned_says_pseudo']:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
