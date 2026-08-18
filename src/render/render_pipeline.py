# D1-2: render orchestrator (runs in the `concept` env, NOT inside Blender).
# Maps each concept name -> GLB asset, then launches one headless Blender process
# per asset (spread across the 8 GPUs) that runs blender_render.py.
#
#   python -m src.render.render_pipeline \
#       --registry data/assets/registry.json \
#       --out_root data/concepts --n_train 60 --n_held 20 --res 512 --gpus 0,1,2,3,4,5,6,7
#
# registry.json: {"snorfin": "/abs/asset_000.glb", "vekkle": "/abs/asset_001.glb", ...}

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

BLENDER = os.environ.get("BLENDER_BIN", "blender")
HERE = os.path.dirname(os.path.abspath(__file__))
RENDER_SCRIPT = os.path.join(HERE, "blender_render.py")


def render_one(name, glb, out_root, args, gpu):
    out_dir = os.path.join(out_root, name)
    meta = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta) and not args.overwrite:
        return name, "skip(exists)"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Blender needs the system GL/X libs on PATH; keep proxies unset (local render).
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    cmd = [
        BLENDER, "-b", "--python", RENDER_SCRIPT, "--",
        "--glb", glb, "--out", out_dir, "--name", name,
        "--n_train", str(args.n_train), "--n_held", str(args.n_held),
        "--res", str(args.res), "--seed", str(args.seed), "--samples", str(args.samples),
    ]
    log_path = os.path.join(out_root, f"_log_{name}.txt")
    os.makedirs(out_root, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as logf:
        rc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    return name, ("ok" if rc == 0 else f"FAIL rc={rc}") + f" ({dt:.0f}s, gpu{gpu})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True, help="JSON {name: glb_path}")
    ap.add_argument("--out_root", default="data/concepts")
    ap.add_argument("--n_train", type=int, default=60)
    ap.add_argument("--n_held", type=int, default=20)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="render only first N concepts (0=all)")
    args = ap.parse_args()

    with open(args.registry) as f:
        registry = json.load(f)
    # Registry paths are relative to the registry file, not to the caller's
    # current working directory. This makes the dataset portable across hosts.
    registry_dir = os.path.dirname(os.path.abspath(args.registry))
    items = [
        (name, path if os.path.isabs(path) else os.path.normpath(os.path.join(registry_dir, path)))
        for name, path in registry.items()
    ]
    if args.limit:
        items = items[: args.limit]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip() != ""]

    print(f"rendering {len(items)} concepts on GPUs {gpus}")
    results = {}
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = []
        for i, (name, glb) in enumerate(items):
            gpu = gpus[i % len(gpus)]
            futs.append(ex.submit(render_one, name, glb, args.out_root, args, gpu))
        for fut in futs:
            name, status = fut.result()
            results[name] = status
            print(f"  [{status}] {name}")

    ok = sum(1 for s in results.values() if s.startswith("ok") or s.startswith("skip"))
    print(f"done: {ok}/{len(items)} concepts rendered")
    with open(os.path.join(args.out_root, "render_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
