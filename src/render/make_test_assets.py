# Procedural novel-asset generator (Blender script). Creates visually distinct,
# structurally simple "creatures/tools" from random primitive combinations and
# exports each as a .glb. Used to (a) smoke-test the render pipeline without
# depending on Objaverse network access, and (b) as a fallback concept source
# (proposal 3.1 备选方案). Real experiments swap in Objaverse GLBs.
#
#   blender -b --python src/render/make_test_assets.py -- --out data/assets_proc --n 4 --seed 0

import argparse
import math
import os
import random
import sys

import bpy


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def rand_color(rng):
    return (rng.random(), rng.random(), rng.random(), 1.0)


def new_material(rng):
    mat = bpy.data.materials.new("m")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rand_color(rng)
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.2, 0.9)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = rng.choice([0.0, 0.0, 0.8])
    return mat


def add_primitive(kind, location, scale, rng):
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(location=location)
    elif kind == "cube":
        bpy.ops.mesh.primitive_cube_add(location=location)
    elif kind == "cone":
        bpy.ops.mesh.primitive_cone_add(location=location)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(location=location)
    elif kind == "torus":
        bpy.ops.mesh.primitive_torus_add(location=location)
    elif kind == "ico":
        bpy.ops.mesh.primitive_ico_sphere_add(location=location, subdivisions=2)
    obj = bpy.context.active_object
    obj.scale = scale
    obj.rotation_euler = (rng.uniform(0, math.pi), rng.uniform(0, math.pi), rng.uniform(0, math.pi))
    obj.data.materials.append(new_material(rng))
    return obj


def make_one(rng):
    reset()
    kinds = ["sphere", "cube", "cone", "cylinder", "torus", "ico"]
    n_parts = rng.randint(3, 6)
    body_kind = rng.choice(kinds)
    add_primitive(body_kind, (0, 0, 0), (rng.uniform(0.6, 1.1),) * 3, rng)
    for _ in range(n_parts):
        kind = rng.choice(kinds)
        loc = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        s = rng.uniform(0.15, 0.5)
        add_primitive(kind, loc, (s, s, s), rng)
    # optional symmetric pair (limbs) to look more "creature"-like
    if rng.random() < 0.7:
        kind = rng.choice(["cone", "cylinder", "sphere"])
        x = rng.uniform(0.5, 1.0)
        z = rng.uniform(-0.3, 0.6)
        s = rng.uniform(0.15, 0.35)
        add_primitive(kind, (x, 0, z), (s, s, rng.uniform(0.3, 0.8)), rng)
        add_primitive(kind, (-x, 0, z), (s, s, rng.uniform(0.3, 0.8)), rng)


def export_glb(path):
    for o in bpy.context.scene.objects:
        o.select_set(o.type == "MESH")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    paths = []
    for i in range(args.n):
        make_one(random.Random(args.seed * 1000 + i))
        p = os.path.join(args.out, f"asset_{i:03d}.glb")
        export_glb(p)
        paths.append(p)
        print(f"[assets] wrote {p}")
    print("[assets] done", len(paths))


if __name__ == "__main__":
    main()
