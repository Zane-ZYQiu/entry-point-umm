#!/bin/bash
# Entry-point sweep on Janus-Pro-1B, no training anywhere in it.
#
# Same 12 concepts and same 12-way retrieval bank as the four-architecture study, so the sweep sits
# on an axis where the floor (0.052) and the LoRA-trained ceiling (0.625) are already measured.
# Janus has 24 blocks against BAGEL's 28, so the question is whether the usable window reappears at
# a comparable RELATIVE depth -- BAGEL peaked at 3/28 = 0.11 and was dead by 14/28 = 0.50.
# Paths come from the environment; this script lives in a host repo's inject/ directory:
#   HOST_REPO  the upstream host repo (default: this script's parent directory)
#   UMM_REPO   the entry-point-umm checkout, which owns the concept data and the results tree
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
HOST_REPO="${HOST_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
UMM_REPO="${UMM_REPO:?set UMM_REPO to the entry-point-umm checkout}"
UMM_PYTHON="${UMM_PYTHON:-python}"

set -u
cd "$HOSTS_ROOT/Janus"
OUT=$UMM_REPO/results/janus_entry
LOG=$UMM_REPO/logs/janus_entry
mkdir -p "$OUT" "$LOG"
PY=$UMM_PYTHON
NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"

run () {   # run <tag> <gpu> <extra-args...>
  local tag=$1 gpu=$2; shift 2
  [ -s "$OUT/janus_${tag}.json" ] && { echo "skip $tag"; return; }
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    "$PY" inject/entry_patch.py --names $NAMES --bank_names $NAMES \
    --n_gen 8 --n_addr_imgs 8 --gpu "$gpu" --out "$OUT/janus_${tag}.json" "$@" \
    > "$LOG/${tag}.log" 2>&1 || echo "FAIL $tag"
  echo "done $tag"
}

# three workers, one per GPU; layers chosen to bracket the predicted window and the readout
GPUS=(${GPUS:-5 6 7})
LAYERS=(-2 0 2 3 5 8 12 16 20 23 -1)
i=0
for L in "${LAYERS[@]}"; do
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  run "L${L}" "$g" --layer "$L" &
  i=$((i+1))
  if [ $((i % ${#GPUS[@]})) -eq 0 ]; then wait; fi
done
wait
# derangement placebo at the best two sites: same magnitude, same direction statistics, wrong
# concept. Run after the sweep so the sites are known to be the right ones to control.
run "L3_shuffled" "${GPUS[0]}" --layer 3 --shuffle &
run "L5_shuffled" "${GPUS[1]}" --layer 5 --shuffle &
wait
echo "ALL DONE"
