"""Semantic 3D mapping engine. Driven by the Rust/Tauri backend over stdout JSON lines:
  {"type":"progress","stage":..,"stage_progress":..,"progress":..,"message":..}
  {"type":"result", ...annotations summary...}
  {"type":"error","message":..}
"""
import argparse
import importlib.util
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

STAGES = [("frames", 0.05), ("semantics", 0.15), ("sfm", 0.30), ("depth", 0.12),
          ("fusion", 0.20), ("labeling", 0.12), ("export", 0.06)]
PRESETS = {  # keyframe budget (min, max), long side px, voxels per median depth, max mesh triangles
    "fast": dict(frames=(30, 90), size=640, res=96, tris=400_000),
    "balanced": dict(frames=(60, 180), size=800, res=160, tris=1_000_000),
    "high": dict(frames=(120, 300), size=960, res=256, tris=2_000_000),
}
DYNAMIC = ["person", "animal"]


def emit(**msg):
    print(json.dumps(msg), flush=True)


class Progress:
    def __init__(self):
        self.done, self.timings, self.t0 = 0.0, {}, time.time()

    def stage(self, name=None):
        """Close the running stage (records its duration) and open `name`."""
        if self.timings:
            last = list(self.timings)[-1]
            self.timings[last] = round(time.time() - self.timings[last], 2)
            self.done += dict(STAGES)[last]
        if name:
            self.timings[name] = time.time()
            self.name = name
        return self

    def __call__(self, frac, message=""):
        frac = float(min(max(frac, 0), 1))
        emit(type="progress", stage=self.name, stage_progress=round(frac, 3),
             progress=round(self.done + dict(STAGES)[self.name] * frac, 4), message=message)


def check():
    """Import every pipeline dependency (a bare Python with only torch must not look 'ready')."""
    import cv2
    import laspy
    import open3d
    import pycolmap
    import torch
    import transformers

    from . import export, geometry, models, rotation  # import errors surface here, not mid-job
    del export, geometry, models, rotation
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "transformers": transformers.__version__, "open3d": open3d.__version__, "pycolmap": pycolmap.__version__,
            "opencv": cv2.__version__, "laspy": str(laspy.__version__)}
    if info["cuda"]:
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, vram_gb=round(p.total_memory / 2**30, 1))
    emit(type="check", **info)


def run(a):
    import pycolmap
    import torch

    from . import export, geometry as geo
    from .classes import NAMES, SKY, legend
    from . import rotation
    from .models import (DEPTH_MODEL, DEVICE, POSE_MODEL, PROFILES, DepthModel, PoseDepthModel, Segmenter,
                         empty_cache, provenance)

    cfg = PRESETS[a.preset]
    out = Path(a.out)
    work, images, masks = out / "work", out / "frames", out / "work" / "masks"
    for d in (work, images, masks):
        d.mkdir(parents=True, exist_ok=True)
    p = Progress()

    p.stage("frames")(0, f"Selecting sharp keyframes from {len(a.video)} video(s)")
    frames = geo.extract_keyframes(a.video, images, cfg["frames"], cfg["size"], p)
    p(1, f"{len(frames)} keyframes")

    p.stage("semantics")(0, f"Loading Mask2Former ({DEVICE})")
    profile = PROFILES[a.profile]
    seg_id = a.seg_model or profile["seg"][a.preset]
    models_used = [provenance("segmentation", seg_id)]
    seg = Segmenter(seg_id)
    dynamic = [NAMES.index(n) for n in DYNAMIC + (["vehicle"] if a.remove_vehicles else [])]
    for i, f in enumerate(frames):
        rgb = cv2.cvtColor(cv2.imread(str(images / f["name"])), cv2.COLOR_BGR2RGB)
        f["label"], f["conf"] = seg(rgb)
        # COLMAP masks: 0 = ignore features on sky and on moving things
        ignore = np.isin(f["label"], dynamic + [SKY]).astype(np.uint8)
        ignore = cv2.dilate(ignore, np.ones((9, 9), np.uint8))
        (masks / f["name"]).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(masks / (f["name"] + ".png")), (1 - ignore) * 255)
        p((i + 1) / len(frames))
    del seg
    empty_cache()

    p.stage("sfm")(0, "Feature extraction + matching + bundle adjustment (COLMAP)")
    rec = geo.run_sfm(images, masks, work, [f["name"] for f in frames], len(a.video) > 1, cfg["size"], p)
    by_name = {im.name: im for im in rec.images.values() if im.has_pose} if rec else {}
    reg = [f for f in frames if f["name"] in by_name]
    p(1, f"SfM localised {len(reg)}/{len(frames)} frames" + (f", {rec.num_points3D()} sparse points" if rec else ""))

    p.stage("depth")(0, "Depth Anything V2 + per-frame scale alignment to SfM")
    mode, fused, align_err, all_z = "sfm", [], [], []
    if reg:
        dm = DepthModel()
        for i, f in enumerate(reg):
            im = by_name[f["name"]]
            K, dist, T, _ = geo.camera_of(rec, im)
            bgr = cv2.imread(str(images / f["name"]))
            disp = dm(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ab, err = geo.align_depth(disp, K, T, im, rec)
            if ab is not None:
                f.update(K=K, T=T, ab=ab, disp=disp, dist=dist)
                fused.append(f)
                align_err.append(err)
                pts = np.array([rec.points3D[q.point3D_id].xyz for q in im.points2D if q.has_point3D()])
                all_z.extend((pts @ T[:3, :3].T + T[:3, 3])[:, 2])
            p((i + 1) / len(reg))
        del dm
        empty_cache()
    if len(fused) < 0.5 * len(frames):
        # Camera mostly turned on the spot (no parallax): SfM fails, or global SfM places the frames but triangulates
        # too few good points to scale their depth (classroom test video: 66/66 placed, 3 depth-aligned).
        # Rotation-only poses + metric depth instead.
        p(0, f"Depth aligned on {len(fused)}/{len(frames)} frames; trying rotation-only (turn-in-place) mode")
        h, w = cv2.imread(str(images / frames[0]["name"])).shape[:2]
        rot, focal, rot_res = rotation.solve(work / "database.db", {f["name"] for f in frames}, (w, h))
        if len(rot) > len(fused) and len(a.video) == 1:
            mode, reg = "rotation", [f for f in frames if f["name"] in rot]
        # Pure rotation explains most frames only when the camera really turned on the spot, and there it beats
        # DA3-BASE (Class.mp4, same 32 frames: 17.4 vs 17.0 dB). Anything else (walking + turning) goes to DA3.
        if len(rot) < 0.8 * len(frames) and importlib.util.find_spec("depth_anything_3"):
            # shortcut: one DA3 pass on an even subset that fits the GPU (measured on the RTX 3050 at 504 px:
            # 1.4 GB + 37 MB per frame); chunked passes merged by Sim(3) would use every keyframe.
            free = torch.cuda.mem_get_info()[0] / 2**30 if DEVICE == "cuda" else 3.0
            n = min(len(frames), int(np.clip((free - 1.7) / 0.037, 8, 120)))
            if n > len(fused):
                mode = "da3"
                reg = [frames[i] for i in np.linspace(0, len(frames) - 1, n).round().astype(int)]
    if mode == "sfm" and len(fused) < 3:
        raise RuntimeError(f"Only {len(fused)}/{len(frames)} frames could be localised. Move the camera more slowly, "
                           "keep consecutive views overlapping, avoid blank walls and keep the scene lit.")
    if mode == "sfm":
        models_used.append(provenance("depth", DEPTH_MODEL))
        med = float(np.median(all_z))
        far = float(np.percentile(all_z, 95) * 1.5)
        for f in fused:
            f["depth"] = geo.to_depth(geo.undistort(f["disp"], f["K"], f["dist"]), f["ab"], far)
            del f["disp"]
    elif mode == "da3":
        p(0, f"Depth aligned on {len(fused)}/{len(frames)} frames by SfM; Depth Anything 3 poses + depth on {len(reg)}")
        models_used.append(provenance("poses + depth", POSE_MODEL))
        rgbs = [cv2.cvtColor(cv2.imread(str(images / f["name"])), cv2.COLOR_BGR2RGB) for f in reg]
        pm = PoseDepthModel()
        depth, conf, Ts, Ks = pm(rgbs)
        del pm
        empty_cache()
        # DA3-BASE depth is relative: scale it by the median ratio to metric monocular depth on up to 10 frames
        outdoor = np.mean([(f["label"] == SKY).mean() for f in reg]) > 0.03
        depth_id = profile["metric_outdoor" if outdoor else "metric_indoor"]
        p(0.7, f"Metric scale from {depth_id.split('/')[-1]}")
        dm = DepthModel(depth_id)
        models_used.append(provenance("metric depth", depth_id))
        ratios = []
        for i in np.linspace(0, len(reg) - 1, min(10, len(reg))).round().astype(int):
            ok = depth[i] > 0
            ratios.append(np.median(dm(rgbs[i])[ok] / depth[i][ok]))
        del dm, rgbs
        empty_cache()
        scale = float(np.median(ratios))
        allz = depth[:, ::8, ::8].ravel() * scale
        med, far = float(np.median(allz)), float(np.percentile(allz, 95) * 1.2)
        for i, f in enumerate(reg):
            f.pop("disp", None)  # left over from the failed SfM alignment
            Ts[i][:3, 3] *= scale
            d = depth[i] * scale
            d[conf[i] < np.percentile(conf[i], 25)] = 0  # least-confident quarter: depth edges, glass, sky
            f.update(K=Ks[i], T=Ts[i], dist=np.zeros(4), depth=geo.clean_depth(d, far))
        fused = reg
        p(1, f"{len(reg)}/{len(frames)} frames localised (Depth Anything 3), metric scale x{scale:.2f}")
    else:
        outdoor = np.mean([(f["label"] == SKY).mean() for f in reg]) > 0.03
        p(0, f"{len(reg)}/{len(frames)} frames localised (rotation, focal {focal:.0f}px); "
             f"Depth Anything V2 metric ({'outdoor' if outdoor else 'indoor'}) + scale consistency")
        depth_id = profile["metric_outdoor" if outdoor else "metric_indoor"]
        dm = DepthModel(depth_id)
        models_used.append(provenance("metric depth", depth_id))
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
        depths = {}
        for i, f in enumerate(reg):
            T = np.eye(4)
            T[:3, :3] = rot[f["name"]]
            f.pop("disp", None)  # left over from the failed SfM alignment
            f.update(K=K, T=T, dist=np.zeros(4))
            depths[f["name"]] = dm(cv2.cvtColor(cv2.imread(str(images / f["name"])), cv2.COLOR_BGR2RGB))
            p((i + 1) / len(reg) * 0.9)
        scales = rotation.consistent_scales(depths, rot, K, work / "database.db")
        allz = np.concatenate([(depths[f["name"]] * scales[f["name"]])[::8, ::8].ravel() for f in reg])
        med, far = float(np.median(allz)), float(np.percentile(allz, 95) * 1.2)
        for f in reg:
            f["depth"] = geo.clean_depth(depths[f["name"]] * scales[f["name"]], far)
        fused = reg
        del dm
        empty_cache()
    voxel = med / cfg["res"]
    for f in fused:
        bgr = cv2.imread(str(images / f["name"]))
        f["rgb"] = cv2.cvtColor(geo.undistort(bgr, f["K"], f["dist"]), cv2.COLOR_BGR2RGB)
        f["label"] = geo.undistort(f["label"], f["K"], f["dist"], nearest=True)
        f["conf"] = geo.undistort(f["conf"], f["K"], f["dist"], nearest=True)
        f["depth"][np.isin(f["label"], dynamic + [SKY])] = 0  # sky has no surface; movers would leave ghosts
    fused = [f for f in fused if f["depth"].any()]  # all masked or beyond `far`: nothing to fuse, and Open3D aborts
    if len(fused) < 3:
        raise RuntimeError("Too few frames with usable depth: sky or moving people/vehicles fill most of the view.")

    want = voxel
    voxel, blocks = geo.fit_voxel(fused, voxel, far)
    p.stage("fusion")(0, f"TSDF fusion, voxel {voxel:.4f}" + (f" (coarsened from {want:.4f} to fit memory)" if voxel > want else ""))
    for i, vol in enumerate(geo.tsdf(fused, voxel, far, blocks)):
        p((i + 1) / len(fused) * 0.8)
    p(0.8, f"{vol.hashmap().size()} voxel blocks used of {blocks} estimated")
    mesh, pcd = geo.extract(vol)
    del vol
    mesh = geo.clean_mesh(mesh, cfg["tris"])
    # mesh renders from the cameras the splat trainer holds out (same rule as splat.HOLDOUT), so both
    # outputs are scored on identical views
    if len(fused) >= 16:
        (out / "eval").mkdir(exist_ok=True)
        held = range(0, len(fused), 8)
        views = [(fused[i]["K"], fused[i]["T"], fused[i]["rgb"].shape[1], fused[i]["rgb"].shape[0]) for i in held]
        for i, (img, _) in zip(held, geo.render_mesh(mesh, views)):
            cv2.imwrite(str(out / "eval" / f"mesh_{i:04d}.png"), cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    p(1, f"{len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    p.stage("labeling")(0, "Multi-view semantic voting")
    V, VC = np.asarray(mesh.vertices), np.asarray(mesh.vertex_colors)
    m_lab, m_conf, m_seen, psnr = geo.vote(V, VC, fused, voxel)
    p(0.5)
    P, PC = np.asarray(pcd.points), np.asarray(pcd.colors)
    p_lab, p_conf, _, _ = geo.vote(P, PC, fused, voxel)
    p(0.8, "Gravity alignment + object instances")
    S, scale, ground = geo.gravity_transform(V, m_lab, fused, voxel, a.camera_height)
    mesh.transform(S)
    pcd.transform(S)
    voxel *= scale
    P = np.asarray(pcd.points)
    objects = geo.instances(P, p_lab, voxel)
    p(1)

    p.stage("export")(0, "Writing PLY / OBJ / GLB / LAS")
    export.write_mesh(out, mesh, m_lab)
    export.write_points(out, P, PC, p_lab, p_conf, voxel)
    export.write_sidecars(out, "mesh", m_lab, m_conf)
    export.write_sidecars(out, "points", p_lab, p_conf)
    if mode == "sfm":
        rec.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(S[:3, :3] / scale), S[:3, 3]))
        (out / "colmap" / "sparse" / "0").mkdir(parents=True, exist_ok=True)
        rec.write_text(out / "colmap" / "sparse" / "0")  # ready for gsplat / nerfstudio 3DGS training

    tri = np.asarray(mesh.triangles)
    t = np.asarray(mesh.vertices)[tri]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    tri_lab = m_lab[tri[:, 0]]
    class_stats = [{"id": c["id"], "name": c["name"], "area": round(float(area[tri_lab == c["id"]].sum()), 4),
                    "points": int((p_lab == c["id"]).sum()),
                    "mean_conf": round(float(p_conf[p_lab == c["id"]].mean()), 3) if (p_lab == c["id"]).any() else 0}
                   for c in legend()]
    cameras = []
    for f in fused:
        W = S @ np.linalg.inv(f["T"])
        W[:3, :3] /= scale
        h, w = f["depth"].shape
        lab = out / "labels" / f["name"].replace(".jpg", ".png")  # undistorted class map, used by splat training
        lab.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(lab), f["label"])
        cameras.append({"frame": f"frames/{f['name']}", "labels": f"labels/{f['name'].replace('.jpg', '.png')}",
                        "time": round(f["time"], 3), "cam": f["cam"], "width": w, "height": h,
                        "K": f["K"].round(3).tolist(), "dist": [float(x) for x in f["dist"]],
                        "world_from_camera": W.round(5).tolist()})
    metrics = {
        "frames_extracted": len(frames), "frames_registered": len(reg), "frames_fused": len(fused),
        "registration_ratio": round(len(reg) / len(frames), 3), "pose_mode": mode,
        "mesh_vertices": len(mesh.vertices), "mesh_triangles": len(mesh.triangles), "points": len(P),
        "observed_vertex_ratio": round(float((m_seen > 0).mean()), 3),
        "mean_label_confidence": round(float(m_conf.mean()), 3),
        "photometric_psnr_db": round(psnr, 2),
        "voxel_size": round(voxel, 5),
        "units": ("metres (from camera height)" if scale != 1 else
                  "relative" if mode == "sfm" else "metres (approx., monocular metric depth)"),
        "ground_plane_found": ground, "device": DEVICE, "preset": a.preset, "profile": a.profile,
    }
    if mode == "sfm":
        metrics.update(sfm_reprojection_error_px=round(rec.compute_mean_reprojection_error(), 3),
                       sfm_points=rec.num_points3D(), sfm_track_length=round(rec.compute_mean_track_length(), 2),
                       depth_alignment_rel_error=round(float(np.median(align_err)), 4))
    elif mode == "da3":
        metrics.update(focal_px=round(float(np.median([f["K"][0, 0] for f in fused])), 1))
    else:
        metrics.update(rotation_residual_deg=round(float(np.degrees(rot_res)), 3), focal_px=round(focal, 1))
    plan = export.write_floorplan(out, P, p_lab, voxel, metrics["units"])
    p(0.9)
    shutil.rmtree(work, ignore_errors=True)
    p.stage()
    metrics["timings_s"] = dict(p.timings)
    metrics["timings_s"]["total"] = round(time.time() - p.t0, 2)
    annotations = {"version": 1, "legend": legend(), "class_stats": class_stats, "objects": objects,
                   "cameras": cameras, "metrics": metrics, "models": models_used, "floorplan": plan,
                   "masked_classes": sorted(set(dynamic + [SKY])),
                   "files": sorted(str(x.relative_to(out)).replace("\\", "/") for x in out.rglob("*") if x.is_file()
                                   and not str(x.relative_to(out)).startswith(("frames", "labels", "eval")))}
    (out / "annotations.json").write_text(json.dumps(annotations, indent=1))
    emit(type="result", metrics=metrics, objects=len(objects))


def main():
    ap = argparse.ArgumentParser(prog="python -m s3d")
    ap.add_argument("--video", nargs="+", help="one video per camera (multi-camera rigs: several)")
    ap.add_argument("--out")
    ap.add_argument("--preset", choices=list(PRESETS), default="balanced")
    ap.add_argument("--seg-model", help="HF id or local dir (e.g. a fine-tuned checkpoint)")
    ap.add_argument("--profile", choices=["research", "permissive"], default="research",
                    help="model licence profile (permissive: COCO-panoptic semantics, Hypersim metric depth)")
    ap.add_argument("--remove-vehicles", action="store_true", help="treat vehicles as moving objects")
    ap.add_argument("--camera-height", type=float, help="camera height above ground in metres -> metric scale")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.video or not a.out:
        ap.error("--video and --out are required")
    try:
        run(a)
    except Exception as e:  # report to the dashboard, full trace to the log
        traceback.print_exc()
        emit(type="error", message=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
