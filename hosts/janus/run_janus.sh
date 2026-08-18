#!/bin/bash
# RQ5 Janus-Pro-1B (decoupled encoders + shared LLM) cross-task transfer experiment.
# Same 12 concepts / 12-way bank as the BAGEL, Show-o2 and Harmon RQ5 runs, so the four
# architectures land on one comparable sharing-degree spectrum. LoRA on the shared LLM only.
#
# Janus is the KEY point of the spectrum: it is a 1.5B-class model like Show-o2/Harmon but
# keeps decoupled per-task image encoders like BAGEL, so it separates the "sharing degree"
# effect from the model-scale confound (BAGEL is 7B).
#
# Usage: bash inject/run_janus.sh [gpu_c0_und gpu_c0_gen gpu_gen gpu_und]   (default 0 1 6 7)
# Paths come from the environment; this script lives in a host repo's inject/ directory:
#   HOST_REPO  the upstream host repo (default: this script's parent directory)
#   UMM_REPO   the entry-point-umm checkout, which owns the concept data and the results tree
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
HOST_REPO="${HOST_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
UMM_REPO="${UMM_REPO:?set UMM_REPO to the entry-point-umm checkout}"
UMM_PYTHON="${UMM_PYTHON:-python}"

cd "$HOSTS_ROOT/Janus"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

G_C0U=${1:-0}; G_C0G=${2:-1}; G_GEN=${3:-6}; G_UND=${4:-7}

NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"
CKPT=checkpoints/inject
RES=$UMM_REPO/results/rq5/janus
mkdir -p $CKPT $RES logs

train() { CUDA_VISIBLE_DEVICES=$1 python inject/train.py --direction $2 --names $NAMES \
    --placement llm --rank 32 --alpha 64 --lr 1e-4 --epochs $3 --batch_size 4 \
    --out_dir $CKPT/$4 --gpu 0 --log_every 20; }
evl() { CUDA_VISIBLE_DEVICES=$1 python inject/eval.py --sides $2 --names $NAMES \
    --bank_names $NAMES --n_gen 8 --gpu 0 ${4:+--lora_dir $CKPT/$4} --out $RES/$3; }

# ---- C0 baseline (base model, zero-shot) both sides ----
( evl $G_C0U "und" C0_und.json      > logs/j_c0_und.log 2>&1 ) &
( evl $G_C0G "gen" C0_gen.json      > logs/j_c0_gen.log 2>&1 ) &
# ---- G-inject (text->image only), then eval BOTH sides ----
( train $G_GEN gen 8 g_gen > logs/j_train_gen.log 2>&1 \
  && evl $G_GEN "und" g_gen_eval_und.json g_gen >> logs/j_train_gen.log 2>&1 \
  && evl $G_GEN "gen" g_gen_eval_gen.json g_gen >> logs/j_train_gen.log 2>&1 ) &
# ---- U-inject (image->text only), then eval BOTH sides ----
( train $G_UND und 10 u_und > logs/j_train_und.log 2>&1 \
  && evl $G_UND "und" u_und_eval_und.json u_und >> logs/j_train_und.log 2>&1 \
  && evl $G_UND "gen" u_und_eval_gen.json u_und >> logs/j_train_und.log 2>&1 ) &
wait
echo "JANUS_RQ5_DONE"
ls -la $RES/*.json
