#!/bin/bash
# Render the attribute concepts of App. J (Table `tab:attr`). Idempotent: finished prefixes are skipped.
#   8 pseudo-attributes x 8 TRAIN objects x 8 views -> data/attr_concepts/<word>/train (address source)
#   8 pseudo-attributes x 4 HELD objects  x 6 views -> data/attr_concepts/<word>/held  (prototypes)
# Train and held use disjoint objects, azimuth sectors and background palettes.
#   UMM_REPO     this checkout            (default: derived from the script's own location)
#   BLENDER_BIN  Blender executable       (default: blender)
#   NPAR         parallel Blender processes (default: 8)
set -u
export U="${UMM_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export B="${BLENDER_BIN:-blender}"
cd "$U"
WORDS=(zorvic plenth quarnel vesquin trimbel glorfen nubrisk skavet)
TRAIN_OBJ=(teapot boot owl elephant lantern mushroom turtle army_tank)
HELD_OBJ=(mug barrel penguin backpack)
jobs_list=()
for k in $(seq 0 7); do w=${WORDS[$k]}
  for o in "${TRAIN_OBJ[@]}"; do jobs_list+=("$k $w $o train 8"); done
  for o in "${HELD_OBJ[@]}"; do jobs_list+=("$k $w $o held 6"); done
done
run() { k=$1; w=$2; o=$3; sp=$4; n=$5
  out=$U/data/attr_concepts/$w/$sp; last=$(printf "%s/%s_%s_%02d.png" "$out" "$w" "$o" $((n-1)))
  [ -s "$last" ] && return
  g=$(ls "$U/data/objaverse_glb/$o/"*.glb | head -1)
  seed=$(( (k*97 + ${#o}*13 + (sp=="held")*1000) ))
  "$B" -t 4 -b --python src/render/blender_render_attr.py -- --glb "$g" --attr "$k" --out "$out" \
     --prefix "${w}_${o}" --n "$n" --split "$sp" --res 512 --samples 32 --seed "$seed" > /dev/null 2>&1 \
     || echo "FAIL $w $o $sp"
}
export -f run
printf "%s\n" "${jobs_list[@]}" | xargs -P "${NPAR:-8}" -L 1 bash -c 'run $0 $1 $2 $3 $4'
python3 - <<PY
import json, os
for k, w in enumerate("${WORDS[*]}".split()):
    d = f"$U/data/attr_concepts/{w}"
    json.dump({"name": w, "attr_index": k, "kind": "attribute",
               "glb": f"/x/objaverse_glb/attr_{k}/none.glb",
               "train_objects": "${TRAIN_OBJ[*]}".split(), "held_objects": "${HELD_OBJ[*]}".split(),
               "n_train": len(os.listdir(d + "/train")), "n_held": len(os.listdir(d + "/held"))},
              open(d + "/meta.json", "w"), indent=1)
PY
