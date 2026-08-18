#!/bin/bash
# Entry-point sweep on hosts 5 and 6: Omni-Diffusion (Dream-7B) and Lumina-DiMOO (LLaDA-8B).
#
# These two were chosen to break the confound left by the first four. The patch works on BAGEL
# (Qwen2.5-7B) and Janus (Llama 1.5B) and is inert on Show-o2 and Harmon (both Qwen2.5-1.5B-Instruct).
# Since BAGEL succeeds on a Qwen2.5 stack and Janus succeeds at 1.5B, neither family nor scale
# separates the groups; what the two failures share is one instruction-tuned checkpoint, confounded
# with everything else about them. So:
#
#   Omni-Diffusion  holds the backbone near BAGEL's (Dream-7B is Qwen2.5-7B-initialised) and changes
#                   the GENERATION PARADIGM to masked discrete diffusion.
#   Lumina-DiMOO    changes the BACKBONE: LLaDA-8B is trained from scratch, the only host here whose
#                   weights never passed through a Qwen or Llama init, and 32 blocks deep.
#
# Every host gets the same four arms, because a flat depth curve on its own is uninterpretable --
# that is the lesson Harmon taught, where a null looked like a finding until the text-to-text control
# showed the instrument was dead:
#   1. depth sweep            where does the window sit, if anywhere
#   2. untouched floor        measured on the same bank and the same generations
#   3. alpha in {2,5}         the closed form's edit size is a property of the HOST's residual
#                             stream, not a choice; a weak edit finding nothing proves nothing
#   4. real-word target       positive control through the identical code path: rotate the pseudo
#                             name onto "elephant" instead of onto a visual address
#   5. derangement placebo    right magnitude, wrong concept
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
export HF_ENDPOINT=https://hf-mirror.com

NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"
WORDS="ax pineapple violin teapot barrel backpack mug elephant mushroom banjo banana turtle"
RES=$UMM_REPO/results/entry_arch
LOGS=$UMM_REPO/logs/entry_arch
mkdir -p "$RES" "$LOGS"

# Omni-Diffusion is 28 blocks, so it takes BAGEL's grid unchanged. Lumina is 32, so its sites are
# chosen at the same RELATIVE depths (0.0, 0.03, 0.13, 0.16, 0.28, 0.38, 0.53, 0.78, 0.88, 1.0).
OMNI_SITES="-2 0 2 3 7 10 14 21 24 -1"
LUMI_SITES="-2 0 3 4 8 11 16 24 27 -1"

# arch layer alpha ngen mode   (mode: 0 normal, 1 deranged, 2 real-word control)
JOBS=$(mktemp)
for L in $OMNI_SITES; do echo "omni $L 1 8 0" >> "$JOBS"; done
for L in $LUMI_SITES; do echo "lumina $L 1 8 0" >> "$JOBS"; done
cat >> "$JOBS" << 'EOF'
omni 3 2 8 0
omni 3 5 8 0
omni 3 1 8 1
omni 3 1 8 2
lumina 4 2 8 0
lumina 4 5 8 0
lumina 4 1 8 1
lumina 4 1 8 2
EOF

run_one() {
  ARCH=$1; L=$2; A=$3; NGEN=$4; MODE=$5; GPU=$6
  TAG="a${A}"; EXTRA=""
  [ "$MODE" = "1" ] && { TAG="${TAG}_shuf"; EXTRA="--shuffle"; }
  [ "$MODE" = "2" ] && { TAG="${TAG}_word"; EXTRA="--word_target $WORDS"; }
  OUT="$RES/${ARCH}_L${L}_${TAG}.json"
  [ "$A" = "1" ] && [ "$MODE" = "0" ] && OUT="$RES/${ARCH}_L${L}.json"
  if [ -s "$OUT" ]; then echo "[skip] $ARCH L$L $TAG"; return 0; fi
  case "$ARCH" in
    omni)   DIR=$HOSTS_ROOT/Omni-Diffusion
            PY=${OMNI_PYTHON:-$UMM_PYTHON}
            export PYTHONPATH=$HOSTS_ROOT/Omni-Diffusion/inject/_stubs ;;
    lumina) DIR=$HOSTS_ROOT/Lumina-DiMOO
            PY=$UMM_PYTHON
            export PYTHONPATH= ;;
  esac
  echo "[run] $ARCH L$L alpha=$A mode=$MODE on gpu $GPU"
  # Pin the device in the ENVIRONMENT, not via --gpu. The ports set CUDA_VISIBLE_DEVICES inside
  # main(), which is after torch has been imported at module scope, so it silently has no effect and
  # every worker lands on physical GPU 0. Exporting it before the interpreter starts cannot be
  # defeated by import order; --gpu 0 then means "the one card this process can see".
  ( cd "$DIR" && CUDA_VISIBLE_DEVICES="$GPU" $PY inject/entry_patch.py \
      --names $NAMES --bank_names $NAMES \
      --layer "$L" --alpha "$A" --n_gen "$NGEN" $EXTRA --gpu 0 --out "$OUT" ) \
      > "$LOGS/${ARCH}_L${L}_${TAG}.log" 2>&1
  echo "[done] $ARCH L$L $TAG rc=$?"
}
export -f run_one
export RES LOGS NAMES WORDS

nl -ba "$JOBS" | xargs -P 8 -L 1 bash -c 'run_one $2 $3 $4 $5 $6 $(( ($1 - 1) % 8 ))' _
rm -f "$JOBS"
echo "=== entry_arch 5+6 sweep finished $(date)"
