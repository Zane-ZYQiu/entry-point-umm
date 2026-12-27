# D1-2/D3: build BAGEL-format training data from rendered concepts, for each
# injection direction. Reuses BAGEL's native dataset loaders unchanged:
#   G-inject  -> parquet (image bytes + captions json)  [T2IIterableDataset]
#   U-inject  -> jsonl  (image path + conversations)     [SftJSONLIterableDataset]
#   C2 text   -> jsonl  (no image, text conversations)   [SftJSONLIterableDataset]
#
# A "run" injects a group of concepts together (proposal: 8 concepts/run). We merge
# the group's images into a single parquet / jsonl.
#
#   python -m src.data_build.build_datasets --concepts_root data/concepts \
#       --names snorfin vekkle ... --direction gen --out_dir data/runs/g_group0

import argparse
import glob
import io
import json
import os
import random
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .captions import (t2i_captions, u_qa, ctext_qa,
                       u_existence_pos, u_existence_neg, u_mcq_naming)


def _train_images(concept_dir, max_imgs=0):
    imgs = sorted(glob.glob(os.path.join(concept_dir, "train", "*.png")))
    return imgs[:max_imgs] if max_imgs else imgs


def build_ginject_parquet(concepts_root, names, out_dir, captions_per_image=8, seed=0,
                          max_train_imgs=0, prior_root=None):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    rows_image, rows_caps = [], []
    n_per = {}
    for name in names:
        imgs = _train_images(os.path.join(concepts_root, name), max_train_imgs)
        n_per[name] = len(imgs)
        for img_path in imgs:
            with open(img_path, "rb") as f:
                img_bytes = f.read()
            # re-encode to guarantee a clean PNG the loader can open
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            buf = io.BytesIO(); im.save(buf, format="PNG")
            caps = t2i_captions(name, k=captions_per_image, rng=rng)
            caps_dict = {str(i): c for i, c in enumerate(caps)}
            rows_image.append(buf.getvalue())
            rows_caps.append(json.dumps(caps_dict))
    # Prior preservation (DreamBooth): the base model's own images of each concept's CLASS under
    # class-word captions, one class image per concept image (written by gen_prior.py).
    n_prior = 0
    if prior_root:
        for name in names:
            glb = json.load(open(os.path.join(concepts_root, name, "meta.json")))["glb"]
            cat = glb.split("/objaverse_glb/")[1].split("/")[0]
            pimgs = sorted(glob.glob(os.path.join(prior_root, cat, "train", "*.png")))
            assert pimgs, f"no prior images for class {cat} under {prior_root}"
            for img_path in pimgs[:n_per[name]]:
                im = Image.open(img_path).convert("RGB")
                buf = io.BytesIO(); im.save(buf, format="PNG")
                caps = t2i_captions(cat.replace("_", " "), k=captions_per_image, rng=rng)
                rows_image.append(buf.getvalue())
                rows_caps.append(json.dumps({str(i): c for i, c in enumerate(caps)}))
                n_prior += 1
    # shuffle rows so concepts interleave
    idx = list(range(len(rows_image))); rng.shuffle(idx)
    rows_image = [rows_image[i] for i in idx]
    rows_caps = [rows_caps[i] for i in idx]
    table = pa.table({"image": rows_image, "captions": rows_caps})
    parquet_dir = os.path.join(out_dir, "t2i")
    os.makedirs(parquet_dir, exist_ok=True)
    pq.write_table(table, os.path.join(parquet_dir, "data.parquet"))
    meta = {"direction": "gen", "names": names, "n_images": len(rows_image),
            "per_concept": n_per, "parquet_dir": parquet_dir, "n_prior": n_prior,
            "prior_root": prior_root}
    with open(os.path.join(out_dir, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[gen] {len(rows_image)} images ({n_prior} prior) -> {parquet_dir}")
    return meta


def _derange(names, rng):
    """Return a permutation with no fixed point (each name maps to a different name)."""
    perm = list(names)
    for _ in range(100):
        rng.shuffle(perm)
        if all(a != b for a, b in zip(names, perm)):
            return dict(zip(names, perm))
    # fallback: rotate by one
    return {n: names[(i + 1) % len(names)] for i, n in enumerate(names)}


def build_uinject_jsonl(concepts_root, names, out_dir, qa_per_image=2, seed=0,
                        max_train_imgs=0, shuffle_names=False):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    img_root = os.path.join(out_dir, "images")
    os.makedirs(img_root, exist_ok=True)
    lines = []
    n_per = {}
    # C3 control: bind each image to a WRONG (deranged) pseudo-name so any accuracy
    # gain must be a training artifact rather than real name<->concept learning.
    label_map = _derange(names, rng) if shuffle_names else {n: n for n in names}
    for name in names:
        imgs = _train_images(os.path.join(concepts_root, name), max_train_imgs)
        label = label_map[name]
        others = [n for n in names if n != label]
        n_per[name] = len(imgs)
        for k, img_path in enumerate(imgs):
            # copy image into the run's image dir (jsonl stores a relative path).
            # Source renders are already clean RGB PNGs -> byte-copy (no re-encode).
            rel = f"{name}_{k:03d}.png"
            dst = os.path.join(img_root, rel)
            if not os.path.exists(dst):
                shutil.copyfile(img_path, dst)

            def add(q, a):
                lines.append({"image": rel, "conversations": [
                    {"from": "human", "value": f"<image>\n{q}"},
                    {"from": "gpt", "value": a}]})

            # QA text uses `label` (== name normally; a wrong name under shuffle).
            # naming / describe (open-form)
            for _ in range(qa_per_image):
                q, a = u_qa(label, rng=rng)
                add(q, a)
            # discriminative formats matching the eval tasks (proposal 3.2 判别/命名)
            add(*u_existence_pos(label, rng=rng))
            if others:
                add(*u_existence_neg(label, rng.choice(others), rng=rng))
                add(*u_mcq_naming(label, others, rng=rng))
    rng.shuffle(lines)
    jsonl_path = os.path.join(out_dir, "uinject.jsonl")
    with open(jsonl_path, "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    meta = {"direction": "und", "names": names, "n_lines": len(lines),
            "per_concept": n_per, "jsonl_path": jsonl_path, "image_dir": img_root}
    with open(os.path.join(out_dir, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[und] {len(lines)} QA lines -> {jsonl_path}")
    return meta


def build_ctext_jsonl(names, out_dir, n_per_concept=40, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    lines = []
    for name in names:
        for _ in range(n_per_concept):
            q, a = ctext_qa(name, rng=rng)
            lines.append({"conversations": [
                {"from": "human", "value": q},
                {"from": "gpt", "value": a},
            ]})
    rng.shuffle(lines)
    jsonl_path = os.path.join(out_dir, "ctext.jsonl")
    with open(jsonl_path, "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    # SftJSONLIterableDataset requires an image_dir arg even for text-only; make one.
    img_root = os.path.join(out_dir, "images")
    os.makedirs(img_root, exist_ok=True)
    meta = {"direction": "text", "names": names, "n_lines": len(lines),
            "jsonl_path": jsonl_path, "image_dir": img_root}
    with open(os.path.join(out_dir, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[text] {len(lines)} text lines -> {jsonl_path}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts_root", default="data/concepts")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--direction", choices=["gen", "und", "text"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--captions_per_image", type=int, default=8)
    ap.add_argument("--qa_per_image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train_imgs", type=int, default=0,
                    help="cap #train images per concept (0=all); for data-size curve")
    ap.add_argument("--prior_root", default=None,
                    help="gen only: add class-prior images (prior-preservation baseline)")
    ap.add_argument("--shuffle_names", action="store_true",
                    help="C3 control: bind images to deranged (wrong) names")
    args = ap.parse_args()

    if args.direction == "gen":
        build_ginject_parquet(args.concepts_root, args.names, args.out_dir,
                              args.captions_per_image, args.seed,
                              max_train_imgs=args.max_train_imgs, prior_root=args.prior_root)
    elif args.direction == "und":
        build_uinject_jsonl(args.concepts_root, args.names, args.out_dir,
                            args.qa_per_image, args.seed,
                            max_train_imgs=args.max_train_imgs,
                            shuffle_names=args.shuffle_names)
    else:
        build_ctext_jsonl(args.names, args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
