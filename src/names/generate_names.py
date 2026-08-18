# D1-2: pseudo-name generation + tokenizer validation.
#
# Produces invented "words" to serve as labels for the novel concepts. A good
# pseudo-name (per proposal 3.1) must:
#   1. tokenize to 1-3 common Qwen2.5 subwords (no pathological long/rare splits);
#   2. not be an existing English word / have no common meaning;
#   3. pass a zero-shot model check (done separately in validate_zeroshot.py).
# This script covers (1) and (2) and writes the survivors to a JSON file. The
# zero-shot stage (3) reads that file and prunes further.

import argparse
import json
import os

# A curated pool of pronounceable invented words. Deliberately avoids real words,
# brand names, and common morphemes. Kept large so that after filtering we still
# have >=24 survivors even under a strict token-length cap.
CANDIDATE_POOL = [
    "snorfin", "vekkle", "grommil", "zabbin", "plindor", "quorvex", "traffle",
    "wuzzle", "brindolt", "flommer", "kestophin", "narvle", "dwibble", "yolquin",
    "morvath", "prenzil", "zhukkel", "clabbin", "frobnix", "gwelter", "hobblenth",
    "jimbrel", "krupnar", "lorvish", "mundрел", "nabbeth", "oxbelly", "purvlok",
    "quimble", "ruvnash", "skellin", "tarnovyl", "urbeck", "vondrel", "wexanth",
    "xylophin", "yendral", "zorbeck", "adnorix", "belfrunt", "cindwel", "delmorak",
    "ebbinox", "fandرel", "glimshaw", "hunterel", "izzlark", "jorvun", "kaddlem-",
    "lumbrix", "mavrenth", "norquil", "opplenth", "parvish", "quenzel", "roskin",
    "sturvel", "thoblin", "umbraxle", "vissnerr", "warblent", "xanthril", "yubbin",
    "zephnark", "brulmet", "crendal", "dwomble", "fribbeck", "grunthol", "hazzent",
]
# strip a couple that accidentally contain non-ascii from manual entry
CANDIDATE_POOL = [w for w in CANDIDATE_POOL if w.isascii() and w.replace("-", "").isalpha()]


def load_english_words():
    """Best-effort set of real English words to reject collisions."""
    words = set()
    for path in ("/usr/share/dict/words", "/usr/share/dict/american-english"):
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="ignore") as f:
                words |= {ln.strip().lower() for ln in f}
    return words


def is_real_word(name, english_words):
    n = name.lower()
    if n in english_words:
        return True
    # reject if it's a real word with a trivial suffix stripped
    for suf in ("s", "ed", "ing", "er", "y"):
        if n.endswith(suf) and n[: -len(suf)] in english_words:
            return True
    return False


def validate_names(tokenizer, pool, max_subwords=3, min_len=5):
    english_words = load_english_words()
    results = []
    for name in pool:
        name = name.strip().lower()
        if len(name) < min_len or not name.isalpha() or not name.isascii():
            continue
        # tokenize as it will appear in text ("a photo of a {name}") — leading space
        # matters for BPE, so probe the space-prefixed form the model actually sees.
        ids = tokenizer.encode(" " + name)
        n_sub = len(ids)
        pieces = [tokenizer.decode([i]) for i in ids]
        real = is_real_word(name, english_words)
        ok = (n_sub <= max_subwords) and (not real)
        results.append({
            "name": name,
            "n_subwords": n_sub,
            "token_ids": ids,
            "pieces": pieces,
            "is_real_word": real,
            "passed_tokenizer": ok,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.path.join(os.environ.get("UMM_MODELS", "models"), "BAGEL-7B-MoT"),
                    help="dir with the Qwen2 tokenizer files (BAGEL ships them)")
    ap.add_argument("--out", default=os.path.join(os.environ.get("UMM_REPO", ".."), "data/names/candidates.json"))
    ap.add_argument("--max_subwords", type=int, default=3)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from src.model_loader import load_tokenizer
    tokenizer, _ = load_tokenizer(args.model_path)

    results = validate_names(tokenizer, CANDIDATE_POOL, max_subwords=args.max_subwords)
    passed = [r for r in results if r["passed_tokenizer"]]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"all": results, "passed_tokenizer": passed}, f, indent=2)

    print(f"pool={len(CANDIDATE_POOL)}  passed_tokenizer={len(passed)}")
    for r in passed[:30]:
        print(f"  {r['name']:14s} -> {r['n_subwords']} subwords {r['pieces']}")
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
