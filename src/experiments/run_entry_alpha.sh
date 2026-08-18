#!/bin/bash
# Magnitude control for the two new hosts, and it decides how the section is written.
#
# The closed form does not choose how big its edit is. It keeps the name state's own deviation norm
# and rotates only the direction, so the size of the edit relative to the state is a property of the
# HOST's residual stream, not of the method. Measured at the peak site:
#
#   Janus-Pro-1B   |delta|/|state| = 1.04     top1 0.583  (93% of its trained ceiling)
#   Show-o2-1.5B   |delta|/|state| = 0.18     top1 at or below floor everywhere shallow
#
# A 5x weaker intervention is a confound, not a result. If Show-o2's name states at a given depth are
# dominated by a component common to all concepts, then "rotate the deviation, keep its norm" is a
# small nudge there, and finding no window would say nothing about depth. So we scale the delta to
# bring the effective magnitude onto Janus's scale and re-measure at the depths where the window is
# predicted to be. Two outcomes, both publishable and quite different:
#
#   * a window appears at matched magnitude -> the window replicates; the closed form's SIZE, not the
#     depth story, is what fails to port, and that is a caveat about the method;
#   * still nothing at any magnitude -> the window genuinely does not replicate on this host, and the
#     depth claim is narrower than two architectures suggested.
#
# The deranged arm at the winning magnitude is what keeps outcome one honest: a large enough edit will
# eventually change the image, and we need to know whether it changes it towards the RIGHT concept.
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
# The real category of each asset, in the same order. Used only by the positive control below.
WORDS="ax pineapple violin teapot barrel backpack mug elephant mushroom banjo banana turtle"
RES=$UMM_REPO/results/entry_arch
LOGS=$UMM_REPO/logs/entry_arch
mkdir -p "$RES" "$LOGS"

# arch layer alpha ngen shuffle
JOBS=$(mktemp)
cat >> "$JOBS" << 'EOF'
showo2 3 2 8 0
showo2 3 5 8 0
showo2 3 10 8 0
showo2 7 5 8 0
showo2 3 5 8 1
harmon 3 2 4 0
harmon 3 5 4 0
harmon 2 5 4 0
harmon 3 5 4 1
showo2 3 1 8 2
harmon 3 1 4 2
EOF

run_one() {
  ARCH=$1; L=$2; A=$3; NGEN=$4; SH=$5; GPU=$6
  TAG="a${A}"; EXTRA=""
  if [ "$SH" = "1" ]; then TAG="${TAG}_shuf"; EXTRA="--shuffle"; fi
  if [ "$SH" = "2" ]; then TAG="${TAG}_word"; EXTRA="--word_target $WORDS"; fi
  OUT="$RES/${ARCH}_L${L}_${TAG}.json"
  if [ -s "$OUT" ]; then echo "[skip] $ARCH L$L $TAG"; return 0; fi
  case "$ARCH" in
    showo2) DIR=$HOSTS_ROOT/Show-o/show-o2 ;;
    harmon) DIR=$HOSTS_ROOT/Harmon ;;
  esac
  echo "[run] $ARCH L$L alpha=$A shuffle=$SH on gpu $GPU"
  ( cd "$DIR" && python inject/entry_patch.py --names $NAMES --bank_names $NAMES \
      --layer "$L" --alpha "$A" --n_gen "$NGEN" $EXTRA --gpu "$GPU" --out "$OUT" ) \
      > "$LOGS/${ARCH}_L${L}_${TAG}.log" 2>&1
  echo "[done] $ARCH L$L $TAG rc=$?"
}
export -f run_one
export RES LOGS NAMES WORDS

nl -ba "$JOBS" | xargs -P 8 -L 1 bash -c 'run_one $2 $3 $4 $5 $6 $(( ($1 - 1) % 8 ))' _
rm -f "$JOBS"
echo "=== alpha control finished $(date)"
