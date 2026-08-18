#!/bin/bash
# D3-4 go/no-go: confirm the DIRECT-training upper bound reaches high same-direction
# accuracy. Runs the generation branch (G-inject -> gen eval) on GPU 0 and the
# understanding branch (U-inject -> und eval) on GPU 1, concurrently.
#   bash run_sanity.sh
# (no `set -e`: a hiccup in one branch must not abort the other or the summary)
# Paths come from the environment so the scripts run outside the machine they were written on:
#   UMM_REPO   this checkout                (default: derived from the script's own location)
#   HOSTS_ROOT directory holding the upstream host repos Janus/, Show-o/, Harmon/, ...
#              (default: the directory containing UMM_REPO)
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
UMM_REPO="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd)}"
HOSTS_ROOT="${HOSTS_ROOT:-$(dirname "$UMM_REPO")}"
UMM_PYTHON="${UMM_PYTHON:-python}"

cd "$UMM_REPO"
export TOKENIZERS_PARALLELISM=false

NAMES="snorfin vekkle grommil zabbin"
CROOT=data/concepts
RUNS=data/runs/sanity
CKPT=checkpoints/sanity
RES=results/sanity
mkdir -p $RUNS $CKPT $RES logs

# ---------- build datasets (skip if already built) ----------
[ -f $RUNS/gen/build_meta.json ] || python -m src.data_build.build_datasets --concepts_root $CROOT --names $NAMES --direction gen --out_dir $RUNS/gen
[ -f $RUNS/und/build_meta.json ] || python -m src.data_build.build_datasets --concepts_root $CROOT --names $NAMES --direction und --out_dir $RUNS/und

# ---------- generation branch (GPU 0) ----------
gen_branch() {
  export CUDA_VISIBLE_DEVICES=0
  echo "[G] C0 base generation eval"
  python -m src.eval.run_eval --concepts_root $CROOT --names $NAMES --sides gen \
      --n_gen 12 --out $RES/C0_gen.json --gpu 0 --seed 0
  echo "[G] train G-inject direct (placement both)"
  python -m src.train.lora_finetune --direction gen --build_meta $RUNS/gen/build_meta.json \
      --placement both --rank 32 --alpha 64 --lr 1e-4 --epochs 3 --warmup_steps 20 \
      --expected_num_tokens 4096 --max_num_tokens 8192 --gen_max_size 512 --gen_min_size 512 \
      --out_dir $CKPT/gen_direct --gpu 0 --log_every 10
  echo "[G] direct generation eval"
  python -m src.eval.run_eval --concepts_root $CROOT --names $NAMES --sides gen \
      --n_gen 12 --lora_dir $CKPT/gen_direct --out $RES/direct_gen.json --gpu 0 --seed 0
}

# ---------- understanding branch (GPU 1) ----------
und_branch() {
  export CUDA_VISIBLE_DEVICES=1
  echo "[U] C0 base understanding eval"
  python -m src.eval.run_eval --concepts_root $CROOT --names $NAMES --sides und \
      --out $RES/C0_und.json --gpu 0 --seed 0
  echo "[U] train U-inject direct (placement both)"
  python -m src.train.lora_finetune --direction und --build_meta $RUNS/und/build_meta.json \
      --placement both --rank 32 --alpha 64 --lr 1e-4 --epochs 4 --warmup_steps 20 \
      --expected_num_tokens 4096 --max_num_tokens 8192 \
      --out_dir $CKPT/und_direct --gpu 0 --log_every 10
  echo "[U] direct understanding eval"
  python -m src.eval.run_eval --concepts_root $CROOT --names $NAMES --sides und \
      --lora_dir $CKPT/und_direct --out $RES/direct_und.json --gpu 0 --seed 0
}

gen_branch > logs/sanity_gen.log 2>&1 &
GEN_PID=$!
und_branch > logs/sanity_und.log 2>&1 &
UND_PID=$!
wait $GEN_PID; wait $UND_PID

echo "===== SANITY SUMMARY ====="
python -m src.eval.sanity_summary --res_dir $RES
echo "SANITY_DONE"
