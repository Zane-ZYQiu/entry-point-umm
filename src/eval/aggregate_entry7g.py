# The ACTIVATION arm of the entry-point sweep, on all seven concept groups, under two encoders.
#
# Why this exists. `aggregate_anchor_only_7g.py` re-measured the WEIGHT arm on seven groups and the
# shape moved a long way: what had read on g0 alone as a flat plateau from layer 3 turned out to be
# a rise to a mid-stack peak, and one paired contrast that had looked real became a null. The
# activation arm was still one group at that point, so Figure~\ref{fig:entry} was plotting two
# curves at different sample sizes and only one of them had survived scaling. This closes that.
#
# It also answers a separate question with the same generations. Identity is a 24-way retrieval hit
# rate under DINOv2, which is a similarity structure and not a ground truth. If the depth window is
# partly an artefact of one encoder's notion of sameness, the paper's central claim is weaker than
# it reads. Every generation here is scored under DINOv2 AND under CLIP's vision tower in the same
# pass, so the two columns differ in nothing whatsoever except the encoder.
#
# Bootstrap is over the seven GROUPS, not over concepts within a group: groups are the independent
# replicates, concepts inside one share a bank and a training run. Same convention as the weight arm,
# so the two curves are directly comparable.
import argparse
import json
import os

import numpy as np

RNG = np.random.default_rng(0)
GROUPS = [f"g{i}" for i in range(7)]
# absolute block index -> the tag run_matrix wrote. -2 is the input embedding, -1 the final norm.
SITES = [(-2, "ti_embed"), (0, "ti_L0"), (3, "ti_L3"), (7, "ti_L7"), (10, "ti_L10"),
         (14, "ti_L14"), (17, "ti_L17"), (21, "ti_L21"), (24, "ti_L24"), (25, "ti_L25"),
         (26, "ti_L26"), (27, "ti_L27"), (-1, "ti_final")]
N_LAYERS = 28


def site_label(layer):
    return {-2: "embed", -1: "norm"}.get(layer, f"L{layer}")


def rel_depth(layer):
    if layer == -2:
        return 0.0
    if layer == -1:
        return 1.0
    return (layer + 1) / N_LAYERS


def load(res, g, tag, side):
    p = os.path.join(res, f"e7_{g}_{tag}_eval_{side}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def boot_groups(vals, n=10000):
    """Bootstrap over GROUPS. Groups are the replicates; concepts within one are not independent."""
    a = np.array([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return None
    bs = [a[RNG.integers(0, a.size, a.size)].mean() for _ in range(n)]
    return {"mean": float(a.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)),
            "sd": float(a.std(ddof=1)) if a.size > 1 else None, "n_groups": int(a.size)}


def paired(a_by_g, b_by_g, n=10000):
    """Paired within group, bootstrapped over groups, plus the k/7 agreement count."""
    pairs = [(x, y) for x, y in zip(a_by_g, b_by_g) if x is not None and y is not None]
    if not pairs:
        return None
    d = np.array([x - y for x, y in pairs], dtype=float)
    bs = [d[RNG.integers(0, d.size, d.size)].mean() for _ in range(n)]
    return {"mean": float(d.mean()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)),
            "k": int((d > 0).sum()), "n": int(d.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/entry7g")
    ap.add_argument("--out", default="results/entry7g/summary_entry7g.json")
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    table, percon = {}, {}
    for layer, tag in SITES:
        dino_g, clip_g, match_g = [], [], []
        for g in GROUPS:
            dg = load(args.res, g, tag, "gen")
            du = load(args.res, g, tag, "und")
            if dg is None:
                dino_g.append(None), clip_g.append(None)
            else:
                gen = dg["generation"]
                dino_g.append(float(np.mean([c["top1_hit_rate"] for c in gen.values()])))
                cl = [c["top1_clip"] for c in gen.values() if "top1_clip" in c]
                clip_g.append(float(np.mean(cl)) if cl else None)
                # per-concept rows, for the content-dependence breakdown
                for name, c in gen.items():
                    percon.setdefault(site_label(layer), {})[name] = {
                        "dino": c["top1_hit_rate"], "clip": c.get("top1_clip"),
                        "sim": c.get("mean_sim_correct"), "group": g}
            if du is None:
                match_g.append(None)
            else:
                # `naming_4way` is the paper's name-matching number: given the image, pick the name
                # from the group. Production is reported separately (§4) and is 0.000 for every
                # activation edit by construction, so it carries no depth information.
                und = du["understanding"]
                match_g.append(float(np.mean([c["naming_4way"] for c in und.values()])))
        table[site_label(layer)] = {
            "layer": layer, "rel": rel_depth(layer),
            "identity_dino": boot_groups(dino_g), "identity_clip": boot_groups(clip_g),
            "matching": boot_groups(match_g),
            "per_group_dino": dino_g, "per_group_clip": clip_g,
        }

    # The two questions this file exists to answer, stated as contrasts rather than as a curve.
    fin = table.get("norm", {})
    for lab, t in table.items():
        if lab == "norm" or not fin:
            continue
        t["vs_norm_dino"] = paired(t["per_group_dino"], fin["per_group_dino"])
        t["vs_norm_clip"] = paired(t["per_group_clip"], fin["per_group_clip"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"sites": table, "per_concept": percon}, open(args.out, "w"), indent=2)

    print(f"{'site':>6s} {'rel':>5s} {'identity (DINOv2)':>26s} {'identity (CLIP)':>26s} "
          f"{'matching':>10s} {'n_g':>4s}")
    for lab, t in table.items():
        d, c, m = t["identity_dino"], t["identity_clip"], t["matching"]
        if d is None:
            print(f"{lab:>6s} {t['rel']:5.2f}  -- not run --")
            continue
        ds = f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
        cs = (f"{c['mean']:.3f} [{c['lo']:.3f},{c['hi']:.3f}]" if c else "  --  ")
        ms = f"{m['mean']:.3f}" if m else " -- "
        print(f"{lab:>6s} {t['rel']:5.2f} {ds:>26s} {cs:>26s} {ms:>10s} {d['n_groups']:4d}")

    # Do the two encoders agree about the SHAPE, which is the only thing the paper argues from?
    have = [(l, t) for l, t in table.items()
            if t["identity_dino"] and t["identity_clip"]]
    if len(have) > 2:
        dv = np.array([t["identity_dino"]["mean"] for _, t in have])
        cv = np.array([t["identity_clip"]["mean"] for _, t in have])
        r = float(np.corrcoef(dv, cv)[0, 1])
        pk_d = have[int(dv.argmax())][0]
        pk_c = have[int(cv.argmax())][0]
        print(f"\nencoder agreement across {len(have)} sites: Pearson r = {r:.3f}; "
              f"peak site DINOv2 = {pk_d}, CLIP = {pk_c}; "
              f"mean |DINOv2 - CLIP| = {np.abs(dv - cv).mean():.3f}")

    if args.md:
        print("\n--- latex rows ---\n")
        for lab, t in table.items():
            d, c = t["identity_dino"], t["identity_clip"]
            if d is None:
                continue
            cs = f"{c['mean']:.3f}" if c else "---"
            print(f"{lab} & {t['rel']:.2f} & {d['mean']:.3f} "
                  f"\\ci{{{d['lo']:.2f}}}{{{d['hi']:.2f}}} & {cs} \\\\")


if __name__ == "__main__":
    main()
