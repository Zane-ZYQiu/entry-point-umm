# Probe-render each candidate GLB and pick, per category, the asset that renders as
# a clean single object. Score = foreground coverage against a neutral-grey bg,
# rewarding assets that fill a reasonable fraction of frame with color variety
# (rejects empty imports and tiny-object-in-a-scene). Assigns a validated pseudo-name
# to each selected category and writes a concept manifest.
#
#   python -m src.render.select_assets --glb_root data/objaverse_glb \
#       --out data/concepts_manifest.json --n_keep 24
import argparse
import glob
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

BLENDER = os.environ.get("BLENDER_BIN", "blender")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "blender_probe.py")


def score_image(path):
    """Foreground coverage + interior color variance for one probe render."""
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = im.shape
    # background estimated from the 4 corners (grey ~0.5 world bg)
    corners = np.concatenate([
        im[:8, :8].reshape(-1, 3), im[:8, -8:].reshape(-1, 3),
        im[-8:, :8].reshape(-1, 3), im[-8:, -8:].reshape(-1, 3)])
    bg = corners.mean(0)
    diff = np.linalg.norm(im - bg[None, None, :], axis=2)
    fg = diff > 0.08
    coverage = float(fg.mean())
    color_var = float(im.reshape(-1, 3).std(0).mean())
    return coverage, color_var


def probe_glb(glb, gpu=0):
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(k, None)
        try:
            subprocess.run([BLENDER, "-b", "--python", PROBE, "--",
                            "--glb", glb, "--out", td, "--n", "3", "--res", "128"],
                           env=env, timeout=180, capture_output=True)
        except subprocess.TimeoutExpired:
            return None
        imgs = sorted(glob.glob(os.path.join(td, "*.png")))
        if not imgs:
            return None
        covs, cvars = [], []
        for p in imgs:
            try:
                c, v = score_image(p)
                covs.append(c); cvars.append(v)
            except Exception:
                pass
        if not covs:
            return None
        return {"coverage": float(np.mean(covs)), "color_var": float(np.mean(cvars))}


def good(metrics):
    if metrics is None:
        return False
    # want the object to occupy a sensible chunk of frame (not empty, not the whole
    # frame = likely a wall/scene), with real color variation.
    return 0.04 <= metrics["coverage"] <= 0.9 and metrics["color_var"] >= 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb_root", default="data/objaverse_glb")
    ap.add_argument("--out", default="data/concepts_manifest.json")
    ap.add_argument("--names", default="data/names/candidates.json")
    ap.add_argument("--n_keep", type=int, default=24)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()

    fetch = json.load(open(os.path.join(args.glb_root, "fetch_summary.json")))
    pool = [x["name"] for x in json.load(open(args.names))["passed_tokenizer"]]
    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]

    # Probe every candidate in parallel across GPUs, then pick best per category.
    cands = []  # (cat, glb)
    for cat, rels in fetch.items():
        for rel in rels:
            glb = os.path.join(args.glb_root, rel)
            if os.path.exists(glb):
                cands.append((cat, glb))
    print(f"[probe] {len(cands)} candidate GLBs across {len(gpus)} GPUs")

    results = {}  # (cat,glb) -> metrics
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = {ex.submit(probe_glb, glb, gpus[i % len(gpus)]): (cat, glb)
                for i, (cat, glb) in enumerate(cands)}
        for fut in as_completed(futs):
            cat, glb = futs[fut]
            m = fut.result()
            results[(cat, glb)] = m
            ok = good(m)
            print(f"[probe] {cat:14s} {os.path.basename(glb)[:12]} "
                  + (f"cov={m['coverage']:.3f} var={m['color_var']:.3f} {'OK' if ok else 'skip'}"
                     if m else "FAIL"))

    selected = []  # (category, glb_path, metrics)
    for cat, rels in fetch.items():
        best, best_metrics = None, None
        for rel in rels:
            glb = os.path.join(args.glb_root, rel)
            m = results.get((cat, glb))
            if good(m) and (best_metrics is None or m["coverage"] > best_metrics["coverage"]):
                best, best_metrics = glb, m
        if best:
            selected.append((cat, best, best_metrics))
            print(f"  -> [{cat}] SELECTED {os.path.basename(best)} cov={best_metrics['coverage']:.3f}")
        else:
            print(f"  -> [{cat}] no usable asset")

    selected = selected[:args.n_keep]
    if len(selected) < args.n_keep:
        print(f"[warn] only {len(selected)} usable assets (< {args.n_keep})")

    manifest = {"concepts": []}
    for i, (cat, glb, m) in enumerate(selected):
        manifest["concepts"].append({
            "name": pool[i], "category": cat,
            "glb": os.path.relpath(glb, os.getcwd()), "probe": m})
    manifest["names"] = [c["name"] for c in manifest["concepts"]]
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[done] {len(selected)} concepts -> {args.out}")
    for c in manifest["concepts"]:
        print(f"  {c['name']:12s} = {c['category']}")


if __name__ == "__main__":
    main()
