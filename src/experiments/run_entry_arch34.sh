#!/bin/bash
# Entry-point depth sweep on architectures 3 and 4: Show-o2-1.5B and Harmon-1.5B.
#
# Both host a 28-layer Qwen2.5-1.5B as the shared stack, so they take the SAME site grid as BAGEL
# and the three curves can be read against each other without rescaling; Janus (24 layers) is the
# one that needs relative depth to line up. Twelve concepts, 12-way bank -- the set used by the
# four-architecture study, so each model's floor and its own LoRA-trained ceiling were measured
# before this sweep existed.
#
# No training anywhere in here: every run reads two states off the frozen model, rotates one onto
# the other in closed form, and hooks the result onto the residual stream.
#
# The two hosts are budgeted differently because they cost differently, not because the protocol
# differs. Show-o2 generates in 50 ODE steps (~45s/image). Harmon runs 64 MAR iterations each
# containing a 100-step diffusion sample, ~5min/image -- 40x more, and 8 generations x 12 concepts
# would be 8 GPU-hours per site. Harmon therefore gets a coarser site grid and 4 generations per
# concept instead of 8. Fewer generations widens Harmon's error bars; it does not shift them, and
# the floor/ceiling it is compared against were measured at 8. Both facts are reported.
# Paths come from the environment so the scripts run outside the machine they were written on:
#   UMM_REPO   this checkout                (default: derived from the script's own location)
#   HOSTS_ROOT directory holding the upstream host repos Janus/, Show-o/, Harmon/, ...
#              (default: the directory containing UMM_REPO)
#   UMM_PYTHON interpreter with the dependencies installed (default: python)
UMM_REPO="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HOSTS_ROOT="${HOSTS_ROOT:-$(dirname "$UMM_REPO")}"
UMM_PYTHON="${UMM_PYTHON:-python}"

set -u
cd "$UMM_REPO"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"
SHOWO2_SITES="-2 0 2 3 7 10 14 21 24 -1"
HARMON_SITES="-2 0 2 3 7 14 -1"
HARMON_NGEN=4
RES=$UMM_REPO/results/entry_arch
LOGS=$UMM_REPO/logs/entry_arch
mkdir -p "$RES" "$LOGS"

# Harmon first: it is the long pole, so it should claim slots before the cheap Show-o2 jobs do.
JOBS=$(mktemp)
for L in $HARMON_SITES; do echo "harmon $L $HARMON_NGEN" >> "$JOBS"; done
for L in $SHOWO2_SITES; do echo "showo2 $L 8" >> "$JOBS"; done

run_one() {
  ARCH=$1; L=$2; NGEN=$3; GPU=$4
  OUT="$RES/${ARCH}_L${L}.json"
  if [ -s "$OUT" ]; then echo "[skip] $ARCH L$L (already done)"; return 0; fi
  case "$ARCH" in
    showo2) DIR=$HOSTS_ROOT/Show-o/show-o2 ;;
    harmon) DIR=$HOSTS_ROOT/Harmon ;;
  esac
  echo "[run] $ARCH L$L n_gen=$NGEN on gpu $GPU"
  ( cd "$DIR" && python inject/entry_patch.py --names $NAMES --bank_names $NAMES \
      --layer "$L" --n_gen "$NGEN" --gpu "$GPU" --out "$OUT" ) \
      > "$LOGS/${ARCH}_L${L}.log" 2>&1
  echo "[done] $ARCH L$L rc=$?"
}
export -f run_one
export RES LOGS NAMES

# GPUs 0,2,4,6 are held by the Show-o2 jobs that survived the rebalance; use 1,3,5,7 here and let
# the pool spill onto the others as they free up.
GPUS=(1 3 5 7 0 2 4 6)
nl -ba "$JOBS" | xargs -P 4 -L 1 bash -c \
  'GPUS=(1 3 5 7 0 2 4 6); run_one $2 $3 $4 ${GPUS[$(( ($1 - 1) % 8 ))]}' _
rm -f "$JOBS"
echo "=== entry_arch sweep finished $(date)"
