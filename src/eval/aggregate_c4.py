# C4 control: is cross-task transfer just SHARED-VOCABULARY GROUNDING?
#
# The mechanism result (RQ4) says transfer is carried by the shared text/understanding pathway.
# That invites a deflationary explanation: maybe nothing "transfers" at all — injection merely
# grounds the pseudo-word's TOKEN EMBEDDING, both directions read the same embedding table, and the
# apparent cross-task gain is a Textual-Inversion side-effect rather than capability transfer.
#
# C4 tests it directly by re-running both injection directions in an embedding-only mode: every
# weight frozen, ONLY the input token embeddings trained (rank-0 textual inversion, higher LR).
#   * If embedding-only reaches a TransferRate comparable to full LoRA, the deflationary reading
#     wins and the paper's claim must be restated as "cross-task transfer ~ shared-vocabulary
#     grounding" (a sharper, still-publishable result).
#   * If it is markedly lower, the concept knowledge is in the WEIGHTS, not just the embedding.
#
# Crucial guard rail: TransferRate is only interpretable when the DIRECT side actually learned the
# concept. If embedding-only fails even at its own direct objective, a low cross-side number says
# nothing about transfer — it just says the control undertrained. This script therefore always
# prints the direct-side accuracy next to the cross-side one and flags that case.
#
#   python -m src.eval.aggregate_c4 --res results/main --out results/main/summary_c4.json
import argparse
import json
import os

import numpy as np

from src.eval.metrics import bootstrap_ci, transfer_rate

GROUPS = ["g0", "g1", "g2"]
# (direction injected, eval side, metric) for the two cross-task measurements
CROSS = {"GtoU": ("gen", "und", "naming_4way"),
         "GtoU_existence": ("gen", "und", "existence_bacc"),
         "UtoG": ("und", "gen", "top1_hit_rate")}
SIDE_KEY = {"und": "understanding", "gen": "generation"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def col(d, side, metric):
    if not d:
        return {}
    pc = d.get(SIDE_KEY[side], {})
    return {n: v[metric] for n, v in pc.items() if v.get(metric) is not None}


def collect(res, mode, group, direction, side, metric):
    """mode: 'lora' (main runs) or 'embed' (C4 runs)."""
    stem = f"{group}_{direction}_eval_{side}" if mode == "lora" \
        else f"embed_{group}_{direction}_eval_{side}"
    return col(load(os.path.join(res, f"{stem}.json")), side, metric)


def block(res, mode, key, seed=0):
    """Cross accuracy, direct accuracy and TransferRate for one measurement, pooled over groups."""
    d_inj, side, metric = CROSS[key]
    # the direct upper bound is the model trained ON the side being evaluated
    direct_dir = side
    zero = col(load(os.path.join(res, f"C0_{side}.json")), side, metric)
    z = bootstrap_ci(list(zero.values()), seed=seed)[0] if zero else float("nan")

    cross_v, direct_v, trs = [], [], []
    for g in GROUPS:
        cross = collect(res, mode, g, d_inj, side, metric)
        direct = collect(res, mode, g, direct_dir, side, metric)
        if not cross or not direct:
            continue
        dmean = bootstrap_ci(list(direct.values()), seed=seed)[0]
        cross_v += list(cross.values())
        direct_v += list(direct.values())
        trs += [transfer_rate(cross[n], z, dmean) for n in cross if n in direct]
    if not trs:
        return None
    m, lo, hi = bootstrap_ci(trs, seed=seed)
    return {"tr_mean": m, "tr_lo": lo, "tr_hi": hi, "n": len(trs),
            "acc_cross": float(np.mean(cross_v)), "acc_direct": float(np.mean(direct_v)),
            "acc_zero": z}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/main")
    ap.add_argument("--out", default="results/main/summary_c4.json")
    args = ap.parse_args()

    summ = {}
    for key in CROSS:
        summ[key] = {m: block(args.res, m, key) for m in ("lora", "embed")}

    print("\n===== C4: embedding-only (rank-0 textual inversion) vs full LoRA =====")
    print(f"{'measurement':16s} {'mode':6s} {'acc_zero':>8s} {'acc_direct':>10s} "
          f"{'acc_cross':>9s} {'TR':>7s} {'TR 95% CI':>16s}")
    for key, modes in summ.items():
        for m, b in modes.items():
            if b is None:
                print(f"{key:16s} {m:6s}   (incomplete — evals still missing)")
                continue
            print(f"{key:16s} {m:6s} {b['acc_zero']:8.3f} {b['acc_direct']:10.3f} "
                  f"{b['acc_cross']:9.3f} {b['tr_mean']:7.2f} "
                  f"[{b['tr_lo']:.2f}, {b['tr_hi']:.2f}]")

    print("\ninterpretation:")
    for key, modes in summ.items():
        lo_, em = modes["lora"], modes["embed"]
        if not lo_ or not em:
            continue
        # guard rail: an embedding-only run that cannot even do its own direct task makes its
        # cross-side number uninformative about transfer
        if em["acc_direct"] - em["acc_zero"] < 0.15:
            print(f"  {key}: embedding-only barely learned the DIRECT task "
                  f"({em['acc_direct']:.2f} vs zero-shot {em['acc_zero']:.2f}) — its cross-task "
                  f"number is NOT evidence about transfer, only about the control undertraining.")
        elif lo_["tr_mean"] < 0.20:
            # with almost no transfer to explain under full LoRA, "embedding-only matches it" is
            # not evidence for the grounding account — there is simply nothing to attribute
            print(f"  {key}: full LoRA itself transfers little on this metric "
                  f"(TR {lo_['tr_mean']:.2f}); the embedding-only comparison is uninformative "
                  f"here and should not be read either way.")
        elif em["tr_mean"] >= lo_["tr_mean"] - 0.10:
            print(f"  {key}: embedding-only MATCHES full LoRA (TR {em['tr_mean']:.2f} vs "
                  f"{lo_['tr_mean']:.2f}) -> transfer is largely shared-vocabulary grounding.")
        else:
            print(f"  {key}: embedding-only is clearly LOWER (TR {em['tr_mean']:.2f} vs "
                  f"{lo_['tr_mean']:.2f}) -> transfer needs WEIGHT updates, not just a grounded "
                  f"token embedding.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summ, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
