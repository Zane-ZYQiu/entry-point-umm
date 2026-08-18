# The method, evaluated the way a method has to be: both sides, real baselines, measured cost.
#
# Every condition here writes ONE adapter and is then scored on BOTH tasks, because the claim is
# about a single artefact usable in both modes. Three families:
#
#   g_all / g_ffn   generation-side injection -- `g_all` is the DreamBooth-style default (adapter on
#                   every linear layer of both experts)
#   u_all / u_ffn   understanding-side injection; `_ffn` restricts the budget to the shared expert's
#                   MLP, the substrate the mechanism identifies
#   j_all / j_ffn   joint generation+understanding training: the obvious way to get a concept usable
#                   on both sides, and the strongest baseline
#   ours_*          the full recipe: write into the shared MLP from the understanding side, then a
#                   short generation pass on `mlp` that calibrates the renderer
#   a_*             Semantic Anchoring: the same single-direction run plus the anchor term
#
# u_r12 is all-linear at the rank whose parameter count matches ffn_und@r32, so "ours wins" can
# never be explained by a different number of trainable parameters.
#
# Directional convention: for a generation-side run the DIRECT task is generation and the CROSS task
# is understanding; for an understanding-side run it is the other way round. Joint runs have no
# cross task by construction -- both numbers are direct -- and are marked as such rather than being
# silently credited with transfer they did not have to earn.
#
#   python -m src.eval.aggregate_recipe
import argparse
import glob
import json
import os

import numpy as np

CKPT = "data/exp/ckpt"
UND_METRIC = "naming_4way"
GEN_METRIC = "top1_hit_rate"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def col(block, metric):
    """Per-concept values for a metric, in a stable concept order."""
    if not block:
        return []
    return [block[k][metric] for k in sorted(block)
            if block[k].get(metric) is not None and block[k][metric] == block[k][metric]]


def mean_ci(vals, seed=0):
    from src.eval.metrics import bootstrap_ci
    if not vals:
        return None
    m, lo, hi = bootstrap_ci(vals, seed=seed)
    return {"mean": float(m), "lo": float(lo), "hi": float(hi), "n": len(vals)}


def paired_diff(a_vals, b_vals, seed=0, n_boot=8000):
    """Bootstrap CI of the mean paired difference over the SAME concepts.

    Comparing two marginal CIs is the wrong test here and much less powerful: the conditions share
    the eight concepts, and concept difficulty dominates the variance.
    """
    a, b = np.asarray(a_vals, float), np.asarray(b_vals, float)
    if a.size == 0 or a.size != b.size:
        return None
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {"mean_diff": float(d.mean()), "lo": lo, "hi": hi,
            "excludes_zero": bool(lo > 0 or hi < 0), "n": int(d.size)}


# ---- condition bookkeeping -----------------------------------------------------------------
def direction_of(tag):
    if tag.startswith("g_") or tag.startswith("gen_"):
        return "gen"
    if tag.startswith("u_") or tag.startswith("und_"):
        return "und"
    if tag.startswith("j_"):
        return "joint"
    if tag.startswith("ours_"):
        return "und"        # the concept is written on the und side; the polish only calibrates
    return "und"


def label_of(tag):
    d = direction_of(tag)
    sub = "shared MLP" if "_ffn" in tag or tag.startswith("ours_") else "all linear"
    if tag.startswith("u_r12"):
        sub = "all linear, rank 12 (param-matched)"
    if d == "joint":
        return f"joint gen+und, {sub}"
    if tag.startswith("ours_"):
        return "ours: und -> shared MLP, then renderer polish"
    if tag.endswith("_anc_s480") or "_anc" in tag:
        return f"{'G' if d == 'gen' else 'U'}-side + semantic anchor"
    return f"{'G' if d == 'gen' else 'U'}-side, {sub}"


def ckpt_dirs(tag, res_dir):
    """Checkpoint dirs whose wall-clock this condition must pay for (warm starts pay both)."""
    prefix = "a_" if res_dir.endswith("anchor") else "r_g0_"
    base = f"{CKPT}/{prefix}{tag}"
    meta = load(f"{base}/lora_meta.json") or {}
    dirs = [base]
    init = meta.get("init_lora")
    while init:
        dirs.append(init)
        meta = load(f"{init}/lora_meta.json") or {}
        init = meta.get("init_lora")
    return dirs


def cost_of(tag, res_dir):
    total, parts, trainable = 0.0, [], None
    for d in ckpt_dirs(tag, res_dir):
        m = load(f"{d}/lora_meta.json")
        if not m or "cost" not in m:
            return None, [], None
        total += m["cost"]["train_seconds"]
        trainable = m["cost"]["trainable_params"]
        parts.append({"dir": os.path.basename(d), "seconds": m["cost"]["train_seconds"],
                      "sec_per_step": m["cost"]["sec_per_step"],
                      "peak_mem_gb": m["cost"]["peak_mem_gb"],
                      "steps": m.get("total_steps")})
    return total, parts, trainable


def read_condition(tag, res_dir, prefix):
    und = load(f"{res_dir}/{prefix}{tag}_eval_und.json")
    gen = load(f"{res_dir}/{prefix}{tag}_eval_gen.json")
    if not und or not gen:
        return None
    u_vals = col(und.get("understanding", {}), UND_METRIC)
    g_vals = col(gen.get("generation", {}), GEN_METRIC)
    d = direction_of(tag)
    seconds, parts, trainable = cost_of(tag, res_dir)
    return {
        "tag": tag, "label": label_of(tag), "direction": d,
        "und_naming": mean_ci(u_vals), "gen_identity": mean_ci(g_vals),
        "und_per_concept": u_vals, "gen_per_concept": g_vals,
        "direct_task": {"gen": "generation", "und": "understanding", "joint": "both"}[d],
        "train_seconds": seconds, "cost_parts": parts, "trainable_params": trainable,
    }


def discover(res_dir, prefix):
    tags = set()
    for p in glob.glob(f"{res_dir}/{prefix}*_eval_gen.json"):
        stem = os.path.basename(p)[len(prefix):-len("_eval_gen.json")]
        tags.add(stem)
    return sorted(tags)


# ---- reporting -----------------------------------------------------------------------------
def fmt(ci):
    if not ci:
        return "     --        "
    return f"{ci['mean']:.3f} [{ci['lo']:.3f},{ci['hi']:.3f}]"


def print_table(conds, floors):
    print("\n" + "=" * 108)
    print("ONE adapter, BOTH tasks. 'direct' is the side that was trained; 'cross' is the other.")
    print(f"floors (zero-shot): understanding naming_4way {floors['und']:.3f} | "
          f"generation identity {floors['gen']:.3f}")
    print("=" * 108)
    print(f"{'tag':<20}{'condition':<34}{'und naming':<22}{'gen identity':<22}{'sec':>7}{'M par':>8}")
    print("-" * 116)
    for c in conds:
        sec = f"{c['train_seconds']:.0f}" if c["train_seconds"] else "--"
        par = f"{c['trainable_params']/1e6:.1f}" if c["trainable_params"] else "--"
        print(f"{c['tag'][:19]:<20}{c['label'][:33]:<34}{fmt(c['und_naming']):<22}"
              f"{fmt(c['gen_identity']):<22}{sec:>7}{par:>8}")
    print("-" * 116)


def contrast(name, a, b, side, out):
    """Paired difference on one side between two conditions."""
    if not a or not b:
        return
    key = "und_per_concept" if side == "und" else "gen_per_concept"
    d = paired_diff(a[key], b[key])
    if not d:
        return
    star = " *" if d["excludes_zero"] else ""
    out[name] = {"side": side, "a": a["tag"], "b": b["tag"], **d}
    print(f"  {name:<52}{side:>5}  {d['mean_diff']:+.3f} "
          f"[{d['lo']:+.3f},{d['hi']:+.3f}]{star}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/recipe")
    ap.add_argument("--prefix", default="r_")
    ap.add_argument("--anchor_res", default="results/anchor")
    ap.add_argument("--out", default="results/recipe/summary_recipe.json")
    args = ap.parse_args()

    # floors: the same zero-shot baseline the main experiment uses, so numbers are comparable
    c0_und = (load("results/main/C0_und.json") or {}).get("understanding", {})
    c0_gen = (load("results/main/C0_gen.json") or {}).get("generation", {})
    floors = {"und": float(np.mean(col(c0_und, UND_METRIC)) or 0.0),
              "gen": float(np.mean(col(c0_gen, GEN_METRIC)) or 0.0)}

    conds = []
    for res_dir, prefix in ((args.res, args.prefix), (args.anchor_res, "a_")):
        for tag in discover(res_dir, prefix):
            c = read_condition(tag, res_dir, prefix)
            if c:
                c["res_dir"] = res_dir
                conds.append(c)
    by = {c["tag"]: c for c in conds}
    print_table(sorted(conds, key=lambda c: (c["direction"], c["tag"])), floors)

    out = {"floors": floors, "conditions": {c["tag"]: c for c in conds}, "contrasts": {}}
    C = out["contrasts"]

    print("\npaired differences over the same 8 concepts (A - B; * = 95% CI excludes 0)")
    print("\n-- does the SUBSTRATE choice matter? all-linear -> shared MLP, same side, same steps")
    contrast("u_ffn_s480 - u_all_s480  (export)", by.get("u_ffn_s480"), by.get("u_all_s480"),
             "gen", C)
    contrast("u_ffn_s480 - u_all_s480  (direct)", by.get("u_ffn_s480"), by.get("u_all_s480"),
             "und", C)
    contrast("u_ffn_s1600 - u_r12_s1600  (export, param-matched)",
             by.get("u_ffn_s1600"), by.get("u_r12_s1600"), "gen", C)
    contrast("g_ffn_s480 - g_all_s480  (export)", by.get("g_ffn_s480"), by.get("g_all_s480"),
             "und", C)

    print("\n-- does the ANCHOR move the export axis without moving the direct axis?")
    contrast("gen_anc_s480 - g_all_s480  (export: und naming)",
             by.get("gen_anc_s480"), by.get("g_all_s480"), "und", C)
    contrast("gen_anc_s480 - g_all_s480  (direct: gen identity)",
             by.get("gen_anc_s480"), by.get("g_all_s480"), "gen", C)
    contrast("und_anc_s480 - u_all_s480  (export: gen identity)",
             by.get("und_anc_s480"), by.get("u_all_s480"), "gen", C)
    contrast("und_anc_s480 - u_all_s480  (direct: und naming)",
             by.get("und_anc_s480"), by.get("u_all_s480"), "und", C)

    # Cost-matched pairs only. Measured wall-clock, not step count: ours_u480_p160 costs 843 s
    # against joint-640's 864 s, whereas ours_u1600_p160 costs 2073 s and pairing it with an 864 s
    # baseline would be comparing 2.4x the compute.
    print("\n-- vs the baselines a practitioner would actually run, AT MATCHED WALL-CLOCK")
    for a, b, note in (("ours_u480_p160", "j_all_s640", "843s vs 864s"),
                       ("ours_u480_p160", "g_all_s960", "843s vs 1151s, ours cheaper"),
                       ("ours_u1600_p320", "j_all_s1280", "2254s vs 1799s, ours dearer"),
                       ("g_ffn_s960", "g_all_s960", "1468s vs 1151s, substrate on the G side"),
                       ("gen_anc_L14_s480", "g_all_s960", "677s vs 1151s, ours cheaper"),
                       ("gen_anc_L14_s480", "j_all_s640", "677s vs 864s, ours cheaper")):
        if by.get(a) and by.get(b):
            print(f"  [{note}]")
            contrast(f"{a} - {b}  (generation)", by[a], by[b], "gen", C)
            contrast(f"{a} - {b}  (understanding)", by[a], by[b], "und", C)

    # generator preservation, incl. GenEval when the shards have been merged
    pres = {}
    for p in sorted(glob.glob(f"{args.res}/preserve_*.json")):
        tag = os.path.basename(p)[len("preserve_"):-len(".json")]
        d = load(p)
        pres[tag] = {"prompt_fidelity_clip_t": d.get("prompt_fidelity_clip_t"),
                     "drift_dino_sim": d.get("drift_dino_sim"),
                     "drift_clip_i": d.get("drift_clip_i")}
    for p in sorted(glob.glob(f"{args.res}/geneval_*.json")):
        tag = os.path.basename(p)[len("geneval_"):-len(".json")]
        if "_shard" in tag:
            continue
        d = load(p)
        pres.setdefault(tag, {})["geneval_overall"] = d.get("overall")
        pres.setdefault(tag, {})["geneval_by_category"] = d.get("by_category")
    if pres:
        out["preservation"] = pres
        print("\n-- collateral damage to the base generator (higher = better preserved)")
        print(f"  {'condition':<26}{'clipT':>8}{'dino':>8}{'clipI':>8}{'GenEval':>9}")
        for tag, v in pres.items():
            g = v.get("geneval_overall")
            print(f"  {tag:<26}"
                  f"{(v.get('prompt_fidelity_clip_t') or float('nan')):>8.3f}"
                  f"{(v.get('drift_dino_sim') or float('nan')):>8.3f}"
                  f"{(v.get('drift_clip_i') or float('nan')):>8.3f}"
                  f"{(g if g is not None else float('nan')):>9.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}  ({len(conds)} conditions)")


if __name__ == "__main__":
    main()
