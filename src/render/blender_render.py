# D1-2: Blender render worker. RUNS INSIDE BLENDER'S PYTHON, e.g.
#   blender -b --python src/render/blender_render.py -- \
#       --glb asset.glb --out data/concepts/snorfin --name snorfin \
#       --n_train 60 --n_held 20 --res 512 --seed 0
#
# Renders many views of one 3D asset with randomized camera azimuth/elevation,
# background colour, lighting, and small material perturbations. Train and held-out
# images are drawn from DISJOINT azimuth sectors and DISJOINT background palettes so
# the held-out set genuinely tests generalisation (proposal 3.1).
#
# Uses Cycles on GPU (OptiX/CUDA) when available, else CPU. Writes:
#   {out}/train/{name}_{i:03d}.png , {out}/held/{name}_{i:03d}.png , {out}/meta.json

import argparse
import json
import math
import os
import random
import sys

import bpy
import mathutils


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n_train", type=int, default=60)
    ap.add_argument("--n_held", type=int, default=20)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=48, help="Cycles samples")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE_NEXT"])
    return ap.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_engine(engine, samples, res):
    scene = bpy.context.scene
    scene.render.engine = engine
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.film_transparent = False
    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        prefs = bpy.context.preferences.addons["cycles"].preferences
        chosen = "NONE"
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                if any(d.type == backend for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    chosen = backend
                    break
            except Exception:
                continue
        if chosen == "NONE":
            scene.cycles.device = "CPU"
        print(f"[blender] cycles device = {chosen}")


def import_asset(glb_path):
    ext = os.path.splitext(glb_path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=glb_path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=glb_path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=glb_path)
    elif ext == ".blend":
        with bpy.data.libraries.load(glb_path) as (src, dst):
            dst.objects = src.objects
        for o in dst.objects:
            if o is not None:
                bpy.context.collection.objects.link(o)
    else:
        raise ValueError(f"unsupported asset ext {ext}")
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def normalize_objects(mesh_objects):
    """Center the asset at origin and scale so its bounding sphere ~ unit radius."""
    import numpy as np
    pts = []
    for o in mesh_objects:
        for v in o.bound_box:
            pts.append(o.matrix_world @ mathutils.Vector(v))
    pts = np.array([[p.x, p.y, p.z] for p in pts])
    center = pts.mean(axis=0)
    radius = max(1e-6, float(np.linalg.norm(pts - center, axis=1).max()))
    scale = 1.0 / radius
    # Parent all meshes to an empty, then transform the empty.
    bpy.ops.object.empty_add(location=(0, 0, 0))
    root = bpy.context.active_object
    for o in mesh_objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.ops.object.parent_set(type="OBJECT", keep_transform=True)
    root.location = (-center[0] * scale, -center[1] * scale, -center[2] * scale)
    root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    return root


def look_at(cam, target=mathutils.Vector((0, 0, 0))):
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def place_camera(azimuth_deg, elevation_deg, radius=2.8):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    x = radius * math.cos(el) * math.cos(az)
    y = radius * math.cos(el) * math.sin(az)
    z = radius * math.sin(el)
    cam = bpy.data.objects.get("Camera")
    if cam is None:
        cam_data = bpy.data.cameras.new("Camera")
        cam = bpy.data.objects.new("Camera", cam_data)
        bpy.context.collection.objects.link(cam)
    cam.location = (x, y, z)
    look_at(cam)
    bpy.context.scene.camera = cam
    return cam


def set_world_background(rgb, strength):
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bg.inputs[1].default_value = strength


def add_sun(rng):
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = rng.uniform(2.0, 6.0)
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (rng.uniform(0, math.pi / 2), rng.uniform(0, math.pi / 2),
                          rng.uniform(0, 2 * math.pi))
    return sun


def perturb_materials(mesh_objects, rng, hue_jitter=0.12, rough_jitter=0.25):
    """Small random tweak of base colour hue + roughness for material variety."""
    import colorsys
    for o in mesh_objects:
        for slot in o.material_slots:
            mat = slot.material
            if mat is None or not mat.use_nodes:
                continue
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is None:
                continue
            base = bsdf.inputs.get("Base Color")
            if base is not None:
                r, g, b, a = base.default_value
                h, s, v = colorsys.rgb_to_hsv(r, g, b)
                h = (h + rng.uniform(-hue_jitter, hue_jitter)) % 1.0
                r2, g2, b2 = colorsys.hsv_to_rgb(h, s, v)
                base.default_value = (r2, g2, b2, a)
            rough = bsdf.inputs.get("Roughness")
            if rough is not None:
                rough.default_value = min(1.0, max(0.0, rough.default_value +
                                                   rng.uniform(-rough_jitter, rough_jitter)))


# Disjoint background palettes: train vs held use different colour families so that
# held-out backgrounds are genuinely unseen.
TRAIN_BG = [(0.9, 0.9, 0.88), (0.15, 0.15, 0.18), (0.8, 0.75, 0.6), (0.2, 0.35, 0.5)]
HELD_BG = [(0.55, 0.2, 0.2), (0.25, 0.5, 0.3), (0.5, 0.5, 0.55), (0.35, 0.3, 0.5)]


def render_split(mesh_objects, name, out_dir, split, n, res, rng,
                 az_range, bg_palette):
    os.makedirs(out_dir, exist_ok=True)
    records = []
    for i in range(n):
        azimuth = rng.uniform(*az_range)
        elevation = rng.uniform(-10, 60)
        radius = rng.uniform(2.5, 3.2)
        place_camera(azimuth, elevation, radius)
        bg = rng.choice(bg_palette)
        bg = tuple(min(1.0, max(0.0, c + rng.uniform(-0.05, 0.05))) for c in bg)
        set_world_background(bg, rng.uniform(0.4, 1.1))
        # fresh sun each frame
        for o in list(bpy.data.objects):
            if o.type == "LIGHT":
                bpy.data.objects.remove(o, do_unlink=True)
        add_sun(rng)
        perturb_materials(mesh_objects, rng)
        fname = f"{name}_{i:03d}.png"
        bpy.context.scene.render.filepath = os.path.join(out_dir, fname)
        bpy.ops.render.render(write_still=True)
        records.append({"file": fname, "azimuth": azimuth, "elevation": elevation,
                        "radius": radius, "bg": bg})
    return records


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    reset_scene()
    setup_engine(args.engine, args.samples, args.res)
    mesh_objects = import_asset(args.glb)
    if not mesh_objects:
        raise RuntimeError(f"no mesh imported from {args.glb}")
    normalize_objects(mesh_objects)

    os.makedirs(args.out, exist_ok=True)
    # Train: azimuth 0-210 deg + TRAIN_BG.  Held: azimuth 210-360 + HELD_BG.
    train = render_split(mesh_objects, args.name, os.path.join(args.out, "train"),
                         "train", args.n_train, args.res, rng, (0, 210), TRAIN_BG)
    held = render_split(mesh_objects, args.name, os.path.join(args.out, "held"),
                        "held", args.n_held, args.res, rng, (210, 360), HELD_BG)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({"name": args.name, "glb": args.glb, "res": args.res,
                   "n_train": len(train), "n_held": len(held),
                   "train": train, "held": held}, f, indent=2)
    print(f"[blender] done {args.name}: {len(train)} train + {len(held)} held -> {args.out}")


if __name__ == "__main__":
    main()
