#!/bin/bash
# App. J, visual addresses: the probes (Table `tab:probe`) and the closed-form edit with alternative
# addresses (Table `tab:vqpatch`). Trains nothing. Finished outputs are skipped.
#   HOSTS_ROOT  directory holding Janus/, Lumina-DiMOO/, Omni-Diffusion/, each with inject/ in place
#   GPU         device index (default 0);  UMM_PYTHON  interpreter (default python)
set -eu
export UMM_REPO="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export HOSTS_ROOT="${HOSTS_ROOT:-$(dirname "$UMM_REPO")}"
PY="${UMM_PYTHON:-python}"; GPU="${GPU:-0}"
RES=$UMM_REPO/results/rebuttal; ADDR=$UMM_REPO/data/exp/addr
NAMES="snorfin vekkle grommil zabbin plindor traffle wuzzle brindolt flommer narvle dwibble yolquin"
mkdir -p "$RES" "$ADDR"

cd "$UMM_REPO"
for h in bagel janus janus_vq lumina omni; do
  [ -s "$ADDR/$h.pt" ] || "$PY" -m src.eval.address_probe_hosts --host $h --out "$ADDR/$h.pt" --gpu $GPU
done
[ -s "$RES/addr_probe.json" ] || \
  "$PY" -m src.eval.address_probe_analyze "$ADDR"/*.pt --out "$RES/addr_probe.json"

janus() { local out=$1; shift; [ -s "$RES/$out" ] || ( cd "$HOSTS_ROOT/Janus" && \
  "$PY" inject/entry_patch.py --names $NAMES --bank_names $NAMES --out "$RES/$out" --gpu $GPU "$@" ); }
janus janusvq_siglip_L2.json --layer 2 --address_path siglip
for l in 0 2 3 5; do janus janusvq_vq_L$l.json --layer $l --address_path vq; done
janus janusvq_vq_L2shuffle.json --layer 2 --address_path vq --shuffle

fg() { local h=$1 dir=$2 l=$3 out=vqpatch_$1_L$3_fg.json; [ -s "$RES/$out" ] || ( cd "$HOSTS_ROOT/$dir" && \
  "$PY" inject/entry_patch.py --names $NAMES --layer $l --pool fg --out "$RES/$out" --gpu $GPU ); }
for l in 4 8; do fg lumina Lumina-DiMOO $l; done
for l in 3 7; do fg omni Omni-Diffusion $l; done
