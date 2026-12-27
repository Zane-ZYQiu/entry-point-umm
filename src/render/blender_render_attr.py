# Attribute concepts (third review: does the entry-point effect extend beyond object identity?).
# RUNS INSIDE BLENDER'S PYTHON:
#   blender_run -b --python src/render/blender_render_attr.py -- \
#       --glb asset.glb --attr 3 --out data/attr_concepts/<pseudo>/train --prefix <pseudo>_o2 \
#       --n 8 --split train --seed 0
#
# A novel ATTRIBUTE is a procedural surface pattern (two colours + pattern type) that replaces every
# material of an asset. Texture coordinates are procedural, so the pattern does not depend on the
# asset's UVs; "Generated" coordinates are normalised to each asset's bounding box, so the pattern has
# the same density on every object. Camera / light / background protocol
# and the disjoint train/held azimuth sectors and palettes are those of blender_render.py.
import argparse
import os
import random
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blender_render import (HELD_BG, TRAIN_BG, add_sun, import_asset,  # noqa: E402
                            normalize_objects, place_camera, reset_scene, set_world_background,
                            setup_engine)

# (pattern, colour A, colour B, scale). Colour pairs are all different, and patterns differ, so
# each attribute is a single conjunction (this pattern in these colours), like a novel word would be.
ATTRS = [
    ("stripes", (0.05, 0.45, 0.45), (0.95, 0.55, 0.10), 5.0),     # teal / orange bands
    ("checker", (0.85, 0.10, 0.45), (0.95, 0.90, 0.30), 4.0),     # magenta / yellow checks
    ("dots",    (0.10, 0.15, 0.50), (0.90, 0.85, 0.75), 6.0),     # navy ground, cream dots
    ("marble",  (0.30, 0.65, 0.25), (0.95, 0.95, 0.95), 3.0),     # green / white veins
    ("brick",   (0.55, 0.25, 0.70), (0.20, 0.20, 0.20), 3.0),     # violet bricks, dark mortar
    ("rings",   (0.90, 0.20, 0.15), (0.15, 0.55, 0.90), 6.0),     # red / sky-blue rings
    ("magic",   (0.95, 0.60, 0.70), (0.10, 0.35, 0.20), 2.0),     # pink / forest swirls
    ("cells",   (0.95, 0.75, 0.10), (0.35, 0.20, 0.10), 5.0),     # gold cells, brown edges
]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--attr", type=int, required=True, help="index into ATTRS; -1 = original")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--split", choices=["train", "held"], required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=32)
    return ap.parse_args(argv)


def attr_material(k):
    pattern, ca, cb, scale = ATTRS[k]
    mat = bpy.data.materials.new(f"attr_{k}")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.55
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    links.new(coord.outputs["Generated"], mapping.inputs["Vector"])   # bbox-normalised: same density on every asset
    vec = mapping.outputs["Vector"]
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*ca, 1.0)
    ramp.color_ramp.elements[1].color = (*cb, 1.0)
    fac = None
    if pattern == "stripes":
        t = nodes.new("ShaderNodeTexWave"); t.wave_type = "BANDS"; t.bands_direction = "Z"
        t.inputs["Scale"].default_value = 1.0
        ramp.color_ramp.interpolation = "CONSTANT"; ramp.color_ramp.elements[1].position = 0.5
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Fac"]
    elif pattern == "checker":
        t = nodes.new("ShaderNodeTexChecker"); t.inputs["Scale"].default_value = 1.0
        t.inputs["Color1"].default_value = (*ca, 1.0); t.inputs["Color2"].default_value = (*cb, 1.0)
        links.new(vec, t.inputs["Vector"])
        links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        return mat
    elif pattern == "dots":
        t = nodes.new("ShaderNodeTexVoronoi"); t.feature = "F1"
        t.inputs["Scale"].default_value = 1.0; t.inputs["Randomness"].default_value = 0.0
        ramp.color_ramp.interpolation = "CONSTANT"; ramp.color_ramp.elements[1].position = 0.32
        ramp.color_ramp.elements[0].color = (*cb, 1.0); ramp.color_ramp.elements[1].color = (*ca, 1.0)
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Distance"]
    elif pattern == "marble":
        t = nodes.new("ShaderNodeTexWave"); t.wave_type = "BANDS"
        t.inputs["Scale"].default_value = 1.0; t.inputs["Distortion"].default_value = 12.0
        t.inputs["Detail"].default_value = 4.0
        ramp.color_ramp.elements[0].position = 0.35; ramp.color_ramp.elements[1].position = 0.65
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Fac"]
    elif pattern == "brick":
        t = nodes.new("ShaderNodeTexBrick"); t.inputs["Scale"].default_value = 1.0
        t.inputs["Color1"].default_value = (*ca, 1.0); t.inputs["Color2"].default_value = (*ca, 1.0)
        t.inputs["Mortar"].default_value = (*cb, 1.0); t.inputs["Mortar Size"].default_value = 0.04
        links.new(vec, t.inputs["Vector"])
        links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        return mat
    elif pattern == "rings":
        t = nodes.new("ShaderNodeTexWave"); t.wave_type = "RINGS"
        t.inputs["Scale"].default_value = 1.0
        ramp.color_ramp.interpolation = "CONSTANT"; ramp.color_ramp.elements[1].position = 0.5
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Fac"]
    elif pattern == "magic":
        t = nodes.new("ShaderNodeTexMagic"); t.turbulence_depth = 2
        t.inputs["Scale"].default_value = 1.0
        ramp.color_ramp.interpolation = "CONSTANT"; ramp.color_ramp.elements[1].position = 0.5
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Fac"]
    elif pattern == "cells":
        t = nodes.new("ShaderNodeTexVoronoi"); t.feature = "DISTANCE_TO_EDGE"
        t.inputs["Scale"].default_value = 1.0
        ramp.color_ramp.interpolation = "CONSTANT"; ramp.color_ramp.elements[1].position = 0.06
        ramp.color_ramp.elements[0].color = (*cb, 1.0); ramp.color_ramp.elements[1].color = (*ca, 1.0)
        links.new(vec, t.inputs["Vector"]); fac = t.outputs["Distance"]
    links.new(fac, ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def apply_material(mesh_objects, mat):
    for o in mesh_objects:
        o.data.materials.clear()
        o.data.materials.append(mat)


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    reset_scene()
    setup_engine("CYCLES", args.samples, args.res)
    mesh_objects = import_asset(args.glb)
    normalize_objects(mesh_objects)
    if args.attr >= 0:
        apply_material(mesh_objects, attr_material(args.attr))
    az_range, palette = ((0, 210), TRAIN_BG) if args.split == "train" else ((210, 360), HELD_BG)
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.n):
        place_camera(rng.uniform(*az_range), rng.uniform(-10, 50), rng.uniform(2.5, 3.1))
        bg = rng.choice(palette)
        set_world_background(tuple(min(1.0, max(0.0, c + rng.uniform(-0.05, 0.05))) for c in bg),
                             rng.uniform(0.5, 1.1))
        for o in list(bpy.data.objects):
            if o.type == "LIGHT":
                bpy.data.objects.remove(o, do_unlink=True)
        add_sun(rng)
        bpy.context.scene.render.filepath = os.path.join(args.out, f"{args.prefix}_{i:02d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[attr] {args.prefix}: {args.n} {args.split} -> {args.out}")


if __name__ == "__main__":
    main()
