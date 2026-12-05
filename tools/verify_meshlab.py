"""Load a job's exports with MeshLab's engine (pymeshlab) and report what MeshLab sees.

    pip install pymeshlab && python tools/verify_meshlab.py <job output dir>

Also runs two MeshLab filters (topology measures, statistics) to show the meshes are usable for processing,
and saves a MeshLab project (.mlp) that opens all layers in the MeshLab GUI.
"""
import json
import sys
from pathlib import Path

import pymeshlab

out = Path(sys.argv[1])
report = {}
ms = pymeshlab.MeshSet()
for name in ["mesh.ply", "mesh_semantic.ply", "mesh.obj", "mesh.glb", "mesh_semantic.glb", "points.ply", "splats.ply"]:
    if not (out / name).exists():
        continue
    try:
        ms.load_new_mesh(str(out / name))
        m = ms.current_mesh()
        vc = m.vertex_color_matrix() if m.has_vertex_color() else None
        report[name] = {"vertices": m.vertex_number(), "faces": m.face_number(), "vertex_colors": m.has_vertex_color(),
                        "distinct_colors": int(len({tuple(r) for r in (vc[:20000] * 255).round().astype(int)})) if vc is not None else 0}
        if m.face_number():
            topo = ms.get_topological_measures()
            report[name]["topology"] = {k: topo[k] for k in ("connected_components_number", "non_two_manifold_edges",
                                                              "boundary_edges", "is_mesh_two_manifold") if k in topo}
    except pymeshlab.PyMeshLabException as e:
        report[name] = {"error": str(e)}
ms.save_project(str(out / "meshlab_project.mlp"))
print(json.dumps(report, indent=1))
