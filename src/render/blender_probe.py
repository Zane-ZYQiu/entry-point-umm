# Fast single-asset probe: import a GLB, normalize, render a few low-res views to
# score whether it's a clean single object (vs empty / a whole scene / degenerate).
# Reuses the import+normalize logic of blender_render.py.
#   blender -b --python src/render/blender_probe.py -- --glb a.glb --out /tmp/p --n 3 --res 128
import argparse
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_render as br  # noqa: E402


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--samples", type=int, default=8)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    br.reset_scene()
    br.setup_engine("CYCLES", args.samples, args.res)
    mesh = br.import_asset(args.glb)
    if not mesh:
        print("[probe] NO_MESH")
        return
    br.normalize_objects(mesh)
    br.set_world_background((0.5, 0.5, 0.5), 1.0)
    br.add_sun(__import__("random").Random(0))
    os.makedirs(args.out, exist_ok=True)
    azims = [30, 150, 270][:args.n]
    for i, az in enumerate(azims):
        br.place_camera(az, 20, 2.9)
        bpy.context.scene.render.filepath = os.path.join(args.out, f"probe_{i:02d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[probe] OK n_mesh={len(mesh)}")


if __name__ == "__main__":
    main()
