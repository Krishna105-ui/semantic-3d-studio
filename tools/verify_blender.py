"""Open a job's exports in Blender (headless) and render the GLBs.

    blender -b --factory-startup --python tools/verify_blender.py -- <job output dir> <render dir>

Imports mesh.glb / mesh_semantic.glb / mesh.obj / mesh.ply / points.ply with Blender's own importers, prints
vertex/face counts and whether vertex colours arrived, and renders the two GLBs (EEVEE) from the first source
camera in annotations.json.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

out, renders = map(Path, sys.argv[sys.argv.index("--") + 1:][:2])
renders.mkdir(parents=True, exist_ok=True)
report = {}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def imported(before):
    return [o for o in bpy.context.scene.objects if o.name not in before]


def load(name):
    before = {o.name for o in bpy.context.scene.objects}
    path = str(out / name)
    if name.endswith(".glb"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif name.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.wm.ply_import(filepath=path)
    objs = [o for o in imported(before) if o.type == "MESH"]
    me = objs[0].data
    report[name] = {"objects": len(objs), "vertices": len(me.vertices), "faces": len(me.polygons),
                    "color_attributes": [a.name for a in me.color_attributes]}
    return objs[0]


def render(obj, name, ann):
    """Emission material from the vertex colours, camera = first source camera (OpenCV -> Blender axes)."""
    mat = bpy.data.materials.new("vc")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = obj.data.color_attributes[0].name
    emit = nt.nodes.new("ShaderNodeEmission")
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], outn.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    # glTF is Y-up; the Blender importer converts to Z-up by rotating +90deg about X. Our world is Y-up too,
    # so apply the same conversion to the camera pose.
    c = ann["cameras"][len(ann["cameras"]) // 3]
    W = Matrix(c["world_from_camera"])
    yup_to_zup = Matrix.Rotation(1.5707963, 4, "X")
    flip = Matrix.Diagonal((1, -1, -1, 1))  # OpenCV camera (z forward, y down) -> Blender camera (-z forward, y up)
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.matrix_world = yup_to_zup @ W @ flip
    w, h, fy = c["width"], c["height"], c["K"][1][1]
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = 2 * __import__("math").atan(h / 2 / fy)
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "Standard"
    sc.render.filepath = str(renders / f"blender_{name}.png")
    bpy.ops.render.render(write_still=True)


ann = json.loads((out / "annotations.json").read_text())
for name in ["mesh.glb", "mesh_semantic.glb"]:
    reset()
    render(load(name), name.replace(".", "_"), ann)
for name in ["mesh.obj", "mesh.ply", "points.ply"]:
    reset()
    load(name)
print("BLENDER_REPORT " + json.dumps(report))
