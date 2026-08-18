#!/bin/bash
# Run all four architecture parameter-sharing traces sequentially on one GPU.
# Usage: bash src/analysis/run_traces.sh [gpu]
# Paths come from the environment so the scripts run outside the machine they were written on:
#   UMM_REPO   this checkout                (default: derived from the script's own location)
#   HOSTS_ROOT directory holding the upstream host repos Janus/, Show-o/, Harmon/, ...
#              (default: the directory containing UMM_REPO)
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
UMM_REPO="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HOSTS_ROOT="${HOSTS_ROOT:-$(dirname "$UMM_REPO")}"
UMM_PYTHON="${UMM_PYTHON:-python}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
GPU=${1:-0}
UC=$UMM_REPO
mkdir -p $UC/results/sharing $UC/logs/sharing

echo "=========== JANUS"
cd "$HOSTS_ROOT/Janus" && \
  CUDA_VISIBLE_DEVICES=$GPU python inject/trace_janus.py --gpu 0 \
  --out $UC/results/sharing/janus.json 2>&1 | tail -25

echo "=========== HARMON"
cd "$HOSTS_ROOT/Harmon" && \
  CUDA_VISIBLE_DEVICES=$GPU python inject/trace_harmon.py --gpu 0 \
  --out $UC/results/sharing/harmon.json 2>&1 | tail -25

echo "=========== SHOWO2"
cd "$HOSTS_ROOT/Show-o/show-o2" && \
  CUDA_VISIBLE_DEVICES=$GPU python inject/trace_showo2.py --gpu 0 \
  --out $UC/results/sharing/showo2.json 2>&1 | tail -25

echo "=========== BAGEL"
cd $UC && CUDA_VISIBLE_DEVICES=$GPU python -m src.analysis.trace_bagel --gpu 0 \
  --out $UC/results/sharing/bagel.json 2>&1 | tail -25

echo "TRACES_DONE"
ls -la $UC/results/sharing/
