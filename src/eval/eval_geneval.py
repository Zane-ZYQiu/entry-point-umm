# GenEval on the injected model: does teaching one concept damage general text-to-image ability?
#
# The method's preservation claim was previously supported only by our own drift statistic (DINOv2
# / CLIP-I similarity to the base model's image under a fixed seed). That measures "did the
# generator move", not "is it still any good". GenEval (Ghosh et al., 2023) measures the latter on
# a standard 553-prompt suite with six compositional skills, so the claim stops depending on a
# homemade metric.
#
# Deviation from the official harness, stated up front: the official scorer detects objects with a
# Mask2Former trained on COCO; we use OWLv2 open-vocabulary detection, the common community
# substitute (no MMDetection dependency). Absolute scores are therefore NOT comparable to published
# GenEval numbers. Every claim we make is a DELTA between an injected model and the base model
# scored by the SAME detector on the SAME prompts and seeds, which the substitution does not touch.
#
#   # base model reference
#   python -m src.eval.eval_geneval --out results/recipe/geneval_base.json --gpu 0
#   # an injected checkpoint
#   python -m src.eval.eval_geneval --lora_dir data/exp/ckpt/r_g0_ours_u1600_p160 \
#       --out results/recipe/geneval_ours.json --gpu 1
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "bagel"))

from src.model_loader import load_bagel_for_inference, build_inferencer, DEFAULT_MODEL_PATH  # noqa

GENEVAL_PARQUET = os.path.join(REPO, "data", "geneval", "validation.parquet")
OWLV2_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "owlv2-base-patch16-ensemble")
CLIP_PATH = os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14")

# official GenEval constants
SCORE_THRESHOLD = 0.3
POSITION_THRESHOLD = 0.1
MAX_OBJECTS = 16
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
          "white", "gray"]


class Detector:
    """OWLv2 open-vocabulary detection, queried with exactly the classes a prompt requires."""

    def __init__(self, path=OWLV2_PATH, device="cuda:0"):
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        self.proc = Owlv2Processor.from_pretrained(path)
        self.model = Owlv2ForObjectDetection.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def detect(self, image, classnames):
        """-> {classname: [ {bbox:[x,y,w,h], score:float}, ... ] } sorted by descending score."""
        queries = [[f"a photo of a {c}" for c in classnames]]
        inputs = self.proc(text=queries, images=image, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        target = torch.tensor([[image.size[1], image.size[0]]], device=self.device)
        res = self.proc.post_process_grounded_object_detection(
            outputs=out, target_sizes=target, threshold=SCORE_THRESHOLD)[0]
        found = {c: [] for c in classnames}
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            c = classnames[int(label)]
            x0, y0, x1, y1 = [float(v) for v in box]
            found[c].append({"bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(score)})
        for c in found:
            found[c].sort(key=lambda d: -d["score"])
            del found[c][MAX_OBJECTS:]
        return found


class ColorClassifier:
    """CLIP zero-shot colour of a cropped object, exactly the official check."""

    def __init__(self, path=CLIP_PATH, device="cuda:0"):
        from src.eval.clip_metrics import ClipScorer
        self.clip = ClipScorer(path, device=device)

    def classify(self, image, bbox, classname):
        x, y, w, h = bbox
        crop = image.crop((max(0, int(x)), max(0, int(y)),
                           min(image.size[0], int(x + w)), min(image.size[1], int(y + h))))
        if crop.size[0] < 4 or crop.size[1] < 4:
            return None
        texts = [f"a photo of a {c} {classname}" for c in COLORS]
        img_f = self.clip.embed_images([crop])          # [1, D], already normalised
        txt_f = self.clip.embed_texts(texts)            # [C, D]
        return COLORS[int((img_f @ txt_f.T)[0].argmax())]


def relative_position(obj_a, obj_b):
    """Position of A relative to B, as the official scorer computes it."""
    boxes = np.array([obj_a["bbox"], obj_b["bbox"]], dtype=float)
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    dims = boxes[:, 2:]
    offset = centers[0] - centers[1]
    # a pair only counts as displaced once the gap exceeds a fraction of the two objects' own size,
    # so touching/overlapping objects produce no relation rather than a coin flip
    revised = np.maximum(np.abs(offset) - POSITION_THRESHOLD * (dims[0] + dims[1]) / 2, 0) \
        * np.sign(offset)
    if np.all(revised == 0):
        return set()
    dx, dy = revised / (np.linalg.norm(offset) + 1e-8)
    rel = set()
    if dx < -0.5:
        rel.add("left of")
    if dx > 0.5:
        rel.add("right of")
    if dy < -0.5:
        rel.add("above")
    if dy > 0.5:
        rel.add("below")
    return rel


def score_image(image, metadata, detector, colorer):
    """1.0 if the image satisfies every requirement in the prompt's metadata, else 0.0."""
    include = metadata.get("include", [])
    exclude = metadata.get("exclude", [])
    classnames = sorted({r["class"] for r in include} | {r["class"] for r in exclude})
    detected = detector.detect(image, classnames)

    correct, reasons = True, []
    matched_groups = []          # index i holds the anchor object for include[i], or None
    for req in include:
        found = detected[req["class"]][:req["count"]]
        if len(found) < req["count"]:
            correct = False
            reasons.append(f"expected {req['count']}x {req['class']}, found {len(found)}")
            matched_groups.append(None)
            continue
        ok = True
        for obj in found:
            if "color" in req:
                got = colorer.classify(image, obj["bbox"], req["class"])
                if got != req["color"]:
                    ok = False
                    reasons.append(f"{req['class']} is {got}, expected {req['color']}")
            if "position" in req:
                expected_rel, anchor_idx = req["position"]
                anchor = matched_groups[anchor_idx] if anchor_idx < len(matched_groups) else None
                if anchor is None:
                    ok = False
                    reasons.append(f"no anchor for '{expected_rel}'")
                elif expected_rel not in relative_position(obj, anchor):
                    ok = False
                    reasons.append(f"{req['class']} not {expected_rel} anchor")
        matched_groups.append(found[0] if ok else None)
        correct = correct and ok
    for req in exclude:
        if len(detected[req["class"]]) >= req["count"]:
            correct = False
            reasons.append(f"too many {req['class']}")
    return float(correct), reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--lora_dir", default=None)
    ap.add_argument("--n_gen", type=int, default=2, help="images per prompt (official uses 4)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N prompts")
    ap.add_argument("--shard", default=None, help="'i/N' to split the prompt list across GPUs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--image_dir", default=None, help="optional: keep the generated images")
    ap.add_argument("--owl_path", default=OWLV2_PATH,
                    help="detector weights (default owlv2-base; rebuttal second detector: owlv2-large)")
    args = ap.parse_args()

    import pandas as pd
    df = pd.read_parquet(GENEVAL_PARQUET)
    rows = df.to_dict("records")
    if args.limit:
        rows = rows[:args.limit]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        rows = rows[i::n]

    torch.cuda.set_device(args.gpu)
    device = f"cuda:{args.gpu}"
    model, vae, tok, ntk, vaet, vitt = load_bagel_for_inference(
        args.model_path, device=device, lora_dir=args.lora_dir)
    inf = build_inferencer(model, vae, tok, ntk, vaet, vitt, device=device)
    detector = Detector(path=args.owl_path, device=device)
    colorer = ColorClassifier(device=device)
    if args.image_dir:
        os.makedirs(args.image_dir, exist_ok=True)

    per_prompt, by_cat = [], {}
    print(f"[geneval] {len(rows)} prompts x {args.n_gen} images | lora={args.lora_dir}", flush=True)
    for pi, row in enumerate(rows):
        meta = json.loads(row["metadata"])
        scores = []
        for k in range(args.n_gen):
            # seed is a pure function of the GenEval prompt id, so base and injected runs face
            # identical noise and the delta is attributable to the weights
            torch.manual_seed(770_000 + int(row["id"]) * 16 + k)
            out = inf(text=row["prompt"], image_shapes=(512, 512), num_timesteps=30,
                      cfg_text_scale=4.0, cfg_img_scale=1.0)
            img = out.get("image")
            if img is None:
                continue
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            s, _ = score_image(img.convert("RGB"), meta, detector, colorer)
            scores.append(s)
            if args.image_dir:
                img.save(os.path.join(args.image_dir, f"{row['id']:04d}_{k}.jpg"), quality=92)
        if not scores:
            continue
        m = float(np.mean(scores))
        per_prompt.append({"id": int(row["id"]), "category": row["category"],
                           "prompt": row["prompt"], "score": m})
        by_cat.setdefault(row["category"], []).append(m)
        if (pi + 1) % 25 == 0:
            done = float(np.mean([p["score"] for p in per_prompt]))
            print(f"  [geneval] {pi+1}/{len(rows)} running overall={done:.3f}", flush=True)

    result = {
        "lora_dir": args.lora_dir, "n_prompts": len(per_prompt), "n_gen": args.n_gen,
        "shard": args.shard,
        "overall": float(np.mean([p["score"] for p in per_prompt])) if per_prompt else None,
        "by_category": {c: float(np.mean(v)) for c, v in sorted(by_cat.items())},
        "n_by_category": {c: len(v) for c, v in sorted(by_cat.items())},
        "per_prompt": per_prompt,
        "detector": os.path.basename(args.owl_path.rstrip("/")) + " (NOT the official Mask2Former; deltas only)",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[geneval] overall={result['overall']:.4f} {result['by_category']} -> {args.out}")


if __name__ == "__main__":
    main()
