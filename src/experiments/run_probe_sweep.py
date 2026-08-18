# Sweep the semantic-address probe over every adapter we have trained.
#
# The point is a single scatter plot the whole paper turns on: semantic-address retrieval (SAR) on
# the x axis, CROSS-task accuracy on the y axis, one point per configuration -- and the same x
# against DIRECT-task accuracy as the control. The thesis predicts a strong relationship in the
# first and none in the second: what a configuration transfers is set by whether the name reached
# the shared semantic code, not by how well it learned its own task.
#
# The configurations span every lever we varied (injection side, adapter placement, constant-budget
# capacity split, semantic anchoring), so this is not a curve fitted to one family.
#
#   python -m src.experiments.run_probe_sweep --gpus 0,1 --out results/probe
import argparse
import json
import os
import queue
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable or "python"
CONCEPTS = os.path.join(REPO, "data", "concepts_real")
CKPT = os.path.join(REPO, "data", "exp", "ckpt")
G0 = ["snorfin", "vekkle", "grommil", "zabbin", "plindor", "traffle", "wuzzle", "brindolt"]


def discover(ckpt_root):
    """Every g0 adapter on disk, tagged with the lever it varies."""
    out = [("base", None, "reference")]
    for d in sorted(os.listdir(ckpt_root)):
        p = os.path.join(ckpt_root, d)
        if not os.path.exists(os.path.join(p, "lora_state.pt")):
            continue
        meta_p = os.path.join(p, "lora_meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        if sorted(meta.get("names", [])) != sorted(G0):
            continue           # only the group the probe's addresses were built for
        if d.startswith("cap_g0_"):
            family = "capacity"
        elif d.startswith("r_g0_"):
            family = "recipe"
        elif d.startswith("a_"):
            family = "anchor"
        elif d.startswith("sub_g0_"):
            family = "substrate"
        elif d.startswith("m_g0_"):
            family = "method"
        elif d.startswith("g0_"):
            family = "main"
        else:
            continue
        out.append((d, p, family))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--out", default="results/probe")
    ap.add_argument("--n_images", type=int, default=8)
    ap.add_argument("--layer", type=int, default=-1)
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    os.makedirs(args.out, exist_ok=True)
    logdir = os.path.join(REPO, "logs", "exp", "probe")
    os.makedirs(logdir, exist_ok=True)
    base_cache = os.path.join(args.out, "base_addresses.pt")

    jobs = [(tag, path) for tag, path, _ in discover(CKPT)
            if not os.path.exists(os.path.join(args.out, f"sar_{tag}.json"))]
    fam = {tag: f for tag, _, f in discover(CKPT)}
    json.dump(fam, open(os.path.join(args.out, "families.json"), "w"), indent=2)
    print(f"[probe-sweep] {len(jobs)} adapters to score on {len(gpus)} gpu(s)")

    # the base reference must exist before anything else reads the cache, or two workers race to
    # write it and later adapters get scored against slightly different references
    if not os.path.exists(base_cache):
        cmd = [PY, "-m", "src.eval.probe_address", "--names", *G0, "--gpu", str(gpus[0]),
               "--n_images", str(args.n_images), "--layer", str(args.layer),
               "--base_cache", base_cache, "--out", os.path.join(args.out, "sar_base.json")]
        with open(os.path.join(logdir, "base.log"), "w") as f:
            rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        print(f"[probe-sweep] base reference rc={rc}")
        jobs = [(t, p) for t, p in jobs if t != "base"]

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    fails = []

    def worker(gpu):
        while True:
            try:
                tag, path = q.get_nowait()
            except queue.Empty:
                return
            cmd = [PY, "-m", "src.eval.probe_address", "--names", *G0, "--gpu", str(gpu),
                   "--n_images", str(args.n_images), "--layer", str(args.layer),
                   "--base_cache", base_cache,
                   "--out", os.path.join(args.out, f"sar_{tag}.json")]
            if path:
                cmd += ["--lora_dir", path]
            with open(os.path.join(logdir, f"{tag}.log"), "w") as f:
                rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
            print(f"[{'ok' if rc == 0 else 'FAIL'}] {tag} (gpu{gpu})", flush=True)
            if rc:
                fails.append(tag)

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[probe-sweep] done, {len(fails)} failed: {fails[:8]}")


if __name__ == "__main__":
    main()
