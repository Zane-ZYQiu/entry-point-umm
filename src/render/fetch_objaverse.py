# Download candidate Objaverse-LVIS GLBs for a curated list of visually-distinct
# categories, straight from hf-mirror (no proxy, internal fast path). For each
# category we grab up to --candidates GLBs, skipping assets that are too large
# (likely full scenes rather than a single object) or too small (degenerate).
#
#   python -m src.render.fetch_objaverse --out data/objaverse_glb \
#       --lvis /tmp/claude-0/lvis.json.gz --paths /tmp/claude-0/object-paths.json.gz \
#       --candidates 3 --min_mb 0.02 --max_mb 25
#
# Runs with proxies unset so it uses the direct hf-mirror egress path.
import argparse
import gzip
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HF = "https://hf-mirror.com/datasets/allenai/objaverse/resolve/main"

# 30 curated categories: compact single objects with mutually-distinct silhouettes
# across domains (food / tools / instruments / containers / animals / vehicles /
# household). We keep the first 24 that yield a cleanly-rendering asset.
CATEGORIES = [
    "banana", "pineapple", "mushroom", "strawberry",           # food
    "ax", "hammer", "scissors",                                  # tools
    "banjo", "guitar", "violin",                                 # instruments
    "teapot", "barrel", "backpack", "mug",                       # containers
    "elephant", "owl", "penguin", "turtle", "butterfly",         # animals
    "airplane", "helicopter", "bicycle", "army_tank",            # vehicles
    "alarm_clock", "binoculars", "boot", "umbrella", "crown",    # household/wearable
    "chandelier", "birdcage", "lantern",                         # decor
]


def _no_proxy_opener():
    # Force a direct connection: strip any inherited proxy env for this process.
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(k, None)
    handler = urllib.request.ProxyHandler({})
    return urllib.request.build_opener(handler)


OPENER = _no_proxy_opener()


def head_size_mb(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with OPENER.open(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return float(n) / 1e6 if n else None
    except Exception:
        return None


def download(url, dst, timeout=180):
    try:
        with OPENER.open(url, timeout=timeout) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        return os.path.getsize(dst) > 0
    except Exception as e:
        if os.path.exists(dst):
            os.remove(dst)
        print(f"  [fail] {url.split('/')[-1]}: {e}")
        return False


def fetch_category(cat, uids, paths, out_root, n_want, min_mb, max_mb, max_probe):
    """Download up to n_want GLBs for one category that pass the size filter."""
    cdir = os.path.join(out_root, cat)
    os.makedirs(cdir, exist_ok=True)
    got = []
    tried = 0
    for uid in uids:
        if len(got) >= n_want or tried >= max_probe:
            break
        rel = paths.get(uid)
        if not rel:
            continue
        tried += 1
        url = f"{HF}/{rel}"
        mb = head_size_mb(url)
        if mb is None or mb < min_mb or mb > max_mb:
            continue
        dst = os.path.join(cdir, f"{uid}.glb")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            got.append(dst)
            continue
        if download(url, dst):
            got.append(dst)
    return cat, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/objaverse_glb")
    ap.add_argument("--lvis", default="/tmp/claude-0/lvis.json.gz")
    ap.add_argument("--paths", default="/tmp/claude-0/object-paths.json.gz")
    ap.add_argument("--candidates", type=int, default=3, help="GLBs to keep per category")
    ap.add_argument("--max_probe", type=int, default=12, help="uids to try per category")
    ap.add_argument("--min_mb", type=float, default=0.02)
    ap.add_argument("--max_mb", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--categories", nargs="+", default=None)
    args = ap.parse_args()

    lvis = json.load(gzip.open(args.lvis))
    paths = json.load(gzip.open(args.paths))
    cats = args.categories or CATEGORIES
    os.makedirs(args.out, exist_ok=True)

    summary = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_category, c, lvis[c], paths, args.out,
                          args.candidates, args.min_mb, args.max_mb, args.max_probe): c
                for c in cats if c in lvis}
        for fut in as_completed(futs):
            cat, got = fut.result()
            summary[cat] = [os.path.relpath(g, args.out) for g in got]
            print(f"[{cat}] {len(got)} glb")

    with open(os.path.join(args.out, "fetch_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    ok = sum(1 for v in summary.values() if v)
    print(f"\n[done] {ok}/{len(cats)} categories have >=1 candidate GLB -> {args.out}")


if __name__ == "__main__":
    main()
