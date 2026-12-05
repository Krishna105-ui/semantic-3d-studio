"""Standard-format exports: PLY, OBJ, GLB, LAS, floor plan PNG + viewer side-cars."""
from pathlib import Path

import cv2
import laspy
import numpy as np
import open3d as o3d

from .classes import NAMES, PALETTE


def recolor(mesh, colors):
    m = o3d.geometry.TriangleMesh(mesh)
    m.vertex_colors = o3d.utility.Vector3dVector(colors)
    return m


def srgb_to_linear(c):
    c = np.asarray(c)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def write_mesh(out: Path, mesh, labels):
    sem = recolor(mesh, PALETTE[labels] / 255.0)
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(out / "mesh_semantic.ply"), sem)
    o3d.io.write_triangle_mesh(str(out / "mesh.obj"), mesh)
    # glTF COLOR_0 is linear by spec (PLY/OBJ colours are conventionally sRGB); Open3D writes values unchanged
    for m, name in ((mesh, "mesh.glb"), (sem, "mesh_semantic.glb")):
        o3d.io.write_triangle_mesh(str(out / name), recolor(m, srgb_to_linear(m.vertex_colors)))


def write_points(out: Path, points, colors, labels, conf, voxel):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out / "points.ply"), pcd)
    # LAS 1.4 point format 7: RGB + 8-bit classification (our class ids) + confidence extra dim
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.offsets = points.min(0)
    header.scales = np.full(3, max(voxel / 20, 1e-5))
    header.add_extra_dim(laspy.ExtraBytesParams(name="confidence", type=np.uint8))
    las = laspy.LasData(header)
    las.x, las.y, las.z = points[:, 0], points[:, 1], points[:, 2]
    rgb = (colors * 65535).astype(np.uint16)
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.classification = labels
    las.confidence = (conf * 255).astype(np.uint8)
    las.write(str(out / "points.las"))


def write_floorplan(out: Path, points, labels, cell, units, max_px=1600):
    """Top-down semantic plan of the gravity-aligned map (Y up), ceiling left out. Each cell shows its highest point's
    class, so walls read as outlines and furniture as blocks on the floor. Returns the plan's geo-reference."""
    P = points[labels != NAMES.index("ceiling")]
    L = labels[labels != NAMES.index("ceiling")]
    if len(P) < 100:
        return None
    lo, hi = np.percentile(P[:, [0, 2]], 0.5, 0), np.percentile(P[:, [0, 2]], 99.5, 0)  # stray floaters
    cell = max(cell, float((hi - lo).max()) / max_px)
    ij = np.floor((P[:, [0, 2]] - lo) / cell).astype(int)
    w, h = (np.floor((hi - lo) / cell).astype(int) + 1)
    ok = (ij >= 0).all(1) & (ij[:, 0] < w) & (ij[:, 1] < h)
    o = np.flatnonzero(ok)[np.argsort(P[ok, 1])]  # ascending height: the highest point is written last
    pad, side = 40, 190
    img = np.full((h + 2 * pad, w + 2 * pad + side, 3), 255, np.uint8)
    img[ij[o, 1] + pad, ij[o, 0] + pad] = PALETTE[L[o]]  # rows = +z (towards the viewer), columns = +x
    ink = (40, 40, 40)
    metric = units.startswith("metres")
    bar = next((b for b in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if b / cell >= w / 6), (hi - lo).max())
    x0, y0 = pad, h + pad + 22
    cv2.line(img, (x0, y0), (x0 + int(bar / cell), y0), ink, 3)
    cv2.putText(img, f"{bar:g} {'m' if metric else 'units'}" + ("" if metric else " (relative scale)"), (x0, y0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    for k, c in enumerate(c for c in np.unique(L[o]) if (L[o] == c).mean() > 0.002):
        y = pad + 22 * k
        cv2.rectangle(img, (w + 2 * pad, y), (w + 2 * pad + 14, y + 14), tuple(int(v) for v in PALETTE[c]), -1)
        cv2.putText(img, NAMES[c], (w + 2 * pad + 22, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "floorplan.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # pixel (col, row) -> world x = x0 + (col - pad + 0.5) * cell, z = z0 + (row - pad + 0.5) * cell
    return {"file": "floorplan.png", "cell": round(cell, 6), "x0": round(float(lo[0]), 5), "z0": round(float(lo[1]), 5),
            "pad_px": pad, "units": "m" if metric else "relative"}


def write_sidecars(out: Path, prefix, labels, conf):
    """Per-vertex label/confidence bytes, same order as the PLY, for the dashboard viewer."""
    labels.astype(np.uint8).tofile(out / f"{prefix}_labels.u8")
    (conf * 255).astype(np.uint8).tofile(out / f"{prefix}_conf.u8")
