#!/bin/bash
# RQ5 Show-o2-1.5B (native-unified / dual-path, intermediate sharing) transfer experiment.
# 12 concepts, single injection per direction, LoRA on the shared Qwen2.5 transformer.
# Uses GPUs 4-7 (so it can run concurrently with the Harmon run on GPUs 0-3).
# Paths come from the environment; this script lives in a host repo's inject/ directory:
#   HOST_REPO  the upstream host repo (default: this script's parent directory)
#   UMM_REPO   the entry-point-umm checkout, which owns the concept data and the results tree
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
HOST_REPO="${HOST_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
UMM_REPO="${UMM_REPO:?set UMM_REPO to the entry-point-umm checkout}"
UMM_PYTHON="${UMM_PYTHON:-python}"

cd "$HOSTS_ROOT/Show-o/show-o2"
export TOKENIZERS_PARALLELISM=false HF_ENDPOINT=https://hf-mirror.com
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"
CKPT=checkpoints/inject
RES=$UMM_REPO/results/rq5/showo2
mkdir -p $CKPT $RES logs

train() { CUDA_VISIBLE_DEVICES=$1 python inject/train.py --direction $2 --names $NAMES \
    --placement llm --rank 32 --alpha 64 --lr 1e-4 --epochs $3 --batch_size 4 \
    --out_dir $CKPT/$4 --gpu 0 --log_every 20; }
evl() { CUDA_VISIBLE_DEVICES=$1 python inject/eval.py --sides $2 --names $NAMES \
    --bank_names $NAMES --n_gen 8 --gpu 0 ${4:+--lora_dir $CKPT/$4} --out $RES/$3; }

( evl 4 "und" C0_und.json > logs/s_c0_und.log 2>&1 ) &
( evl 5 "gen" C0_gen.json > logs/s_c0_gen.log 2>&1 ) &
( train 6 gen 6 g_gen > logs/s_train_gen.log 2>&1
  evl 6 "und" g_gen_eval_und.json g_gen >> logs/s_train_gen.log 2>&1
  evl 6 "gen" g_gen_eval_gen.json g_gen >> logs/s_train_gen.log 2>&1 ) &
( train 7 und 8 u_und > logs/s_train_und.log 2>&1
  evl 7 "und" u_und_eval_und.json u_und >> logs/s_train_und.log 2>&1
  evl 7 "gen" u_und_eval_gen.json u_und >> logs/s_train_und.log 2>&1 ) &
wait
echo "SHOWO2_RQ5_DONE"
ls -la $RES/*.json
