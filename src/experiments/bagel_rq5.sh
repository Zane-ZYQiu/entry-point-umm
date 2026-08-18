#!/bin/bash
# Re-evaluate BAGEL on the SAME 12 RQ5 concepts with a 12-way bank, reusing the existing
# per-group LoRA checkpoints, so its TransferRate is directly comparable to Show-o2/Harmon.
# The 12 concepts span g0 (all 8) + g1 (first 4). Produces results/rq5/bagel/ in the same
# 6-file layout the RQ5 aggregator expects.
# Paths come from the environment so the scripts run outside the machine they were written on:
#   UMM_REPO   this checkout                (default: derived from the script's own location)
#   HOSTS_ROOT directory holding the upstream host repos Janus/, Show-o/, Harmon/, ...
#              (default: the directory containing UMM_REPO)
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
UMM_REPO="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HOSTS_ROOT="${HOSTS_ROOT:-$(dirname "$UMM_REPO")}"
UMM_PYTHON="${UMM_PYTHON:-python}"

cd "$UMM_REPO"
export TOKENIZERS_PARALLELISM=false
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

G0="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt"
G1="flommer narvle dwibble yolquin"
BANK="$G0 $G1"
CK=data/exp/ckpt
RES=results/rq5/bagel
TMP=results/rq5/bagel/_parts
CROOT=data/concepts_real
mkdir -p $RES $TMP logs/rq5

# run one eval: gpu, sides, names, out_filename, [lora_ckpt_name]
run() { CUDA_VISIBLE_DEVICES=$1 python -m src.eval.run_eval --concepts_root $CROOT \
  --names $3 --bank_names $BANK --sides $2 ${5:+--lora_dir $CK/$5} --out $TMP/$4 --n_gen 8; }

# Only GPUs 0-3 are free (Show-o2 uses 4-7). BAGEL-7B is ~65GB, so one job per GPU.
# Wave 1: C0 both sides + G-inject evals (g0,g1).
( run 0 und "$BANK" C0_und.json      > logs/rq5/b_c0_und.log 2>&1 ) &
( run 1 gen "$BANK" C0_gen.json      > logs/rq5/b_c0_gen.log 2>&1 ) &
( run 2 "und gen" "$G0" gGU_g0.json g0_gen_both > logs/rq5/b_g0g.log 2>&1 ) &
( run 3 "und gen" "$G1" gGU_g1.json g1_gen_both > logs/rq5/b_g1g.log 2>&1 ) &
wait
# Wave 2: U-inject evals (g0,g1).
( run 0 "und gen" "$G0" uUG_g0.json g0_und_both > logs/rq5/b_g0u.log 2>&1 ) &
( run 1 "und gen" "$G1" uUG_g1.json g1_und_both > logs/rq5/b_g1u.log 2>&1 ) &
wait

python - <<'PY'
import json, os
TMP="results/rq5/bagel/_parts"; RES="results/rq5/bagel"
def load(p): return json.load(open(os.path.join(TMP,p)))
def merge(a,b,side):
    d=load(a); e=load(b); key="understanding" if side=="und" else "generation"
    out={"understanding":{}, "generation":{}}
    for src in (d,e):
        for k in ("understanding","generation"):
            out[k].update(src.get(k,{}))
    return out
# C0
for s in ("und","gen"):
    json.dump(load(f"C0_{s}.json"), open(f"{RES}/C0_{s}.json","w"), indent=2)
# G-inject merged (g0+g1): understanding=cross G->U, generation=direct gen
g=merge("gGU_g0.json","gGU_g1.json","both")
json.dump(g, open(f"{RES}/g_gen_eval_und.json","w"), indent=2)
json.dump(g, open(f"{RES}/g_gen_eval_gen.json","w"), indent=2)
# U-inject merged: understanding=direct und, generation=cross U->G
u=merge("uUG_g0.json","uUG_g1.json","both")
json.dump(u, open(f"{RES}/u_und_eval_und.json","w"), indent=2)
json.dump(u, open(f"{RES}/u_und_eval_gen.json","w"), indent=2)
print("BAGEL_RQ5 merged ->", RES)
PY
echo "BAGEL_RQ5_DONE"
