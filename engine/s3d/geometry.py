"""Frames -> SfM poses -> scale-aligned depth -> TSDF mesh -> multi-view semantic voting."""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pycolmap

from .classes import GROUND, NAMES, THINGS


# ---------------------------------------------------------------- keyframes
STEP = 0.08          # target image shift between keyframes (fraction of width) -> ~90% overlap
MAX_GAP_S = 1.5      # but at least one keyframe per 1.5 s (forward walking shows little global shift)


def motion_profile(path, progress):
    """Per-frame cost (global image shift via phase correlation + time term) and sharpness."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode video: {Path(path).name} (unsupported codec or corrupt file)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cost, sharp, prev, win = [], [], None, None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        s = 160 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        if prev is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            shift = 0.0
        else:
            (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
            shift = np.hypot(dx, dy) / 160 if resp > 0.05 else 0.15  # low response = large/blurred motion
        cost.append(min(shift, 0.3) + STEP / (MAX_GAP_S * fps))
        prev = g
        if len(cost) % 50 == 0:
            progress(0.6 * min(1.0, len(cost) / n))
    cap.release()
    return np.array(cost), np.array(sharp), fps


def extract_keyframes(videos, image_dir: Path, budget: tuple, long_side: int, progress):
    """Motion-adaptive keyframes: equal image motion between keyframes, sharpest frame per segment.

    budget = (min_frames, max_frames) over all videos; fast pans get more frames, static parts fewer.
    """
    profiles = [motion_profile(v, lambda p, k=k: progress((k + p) / len(videos))) for k, v in enumerate(videos)]
    total_cost = sum(c.sum() for c, _, _ in profiles)
    target = int(np.clip(total_cost / STEP, *budget))
    frames = []
    for cam, (v, (cost, sharp, fps)) in enumerate(zip(videos, profiles)):
        k = max(2, round(target * cost.sum() / total_cost))
        seg = np.minimum((np.cumsum(cost) / cost.sum() * k).astype(int), k - 1)  # segment id per frame
        pick = {int(np.flatnonzero(seg == s)[np.argmax(sharp[seg == s])]) for s in np.unique(seg)}
        (image_dir / f"cam{cam}").mkdir(parents=True, exist_ok=True)
        cap, i = cv2.VideoCapture(str(v)), 0
        while pick:
            ok, img = cap.read()
            if not ok:
                break
            if i in pick:
                pick.discard(i)
                scale = long_side / max(img.shape[:2])
                if scale < 1:
                    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                name = f"cam{cam}/{i:06d}.jpg"
                cv2.imwrite(str(image_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                frames.append({"name": name, "cam": cam, "video_frame": i, "time": i / fps, "sharpness": float(sharp[i])})
                progress(0.6 + 0.4 * len(frames) / target)
            i += 1
        cap.release()
    # drop badly blurred frames, but never so many that coverage collapses
    med = np.median([f["sharpness"] for f in frames])
    keep = [f for f in frames if f["sharpness"] > 0.25 * med]
    if len(keep) >= 0.7 * len(frames):
        for f in frames:
            if f not in keep:
                (image_dir / f["name"]).unlink()
        frames = keep
    if len(frames) < 3:
        raise RuntimeError("Video too short: fewer than 3 usable frames.")
    return frames


# ---------------------------------------------------------------- structure from motion
def run_sfm(image_dir: Path, mask_dir: Path, work: Path, names, multi_cam: bool, long_side: int, progress):
    db = work / "database.db"
    db.unlink(missing_ok=True)
    # Repeatable runs (same video -> same map): seeded RANSAC, image ids in name order (parallel extraction would
    # number images in completion order), single-threaded matching and mapping. Verified bit-identical on 4.2.1.
    pycolmap.set_random_seed(0)
    names = sorted(names)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.mask_path = str(mask_dir)
    with pycolmap.Database.open(db):
        pass  # import_images needs an existing database
    pycolmap.import_images(db, image_dir, camera_mode=pycolmap.CameraMode.PER_FOLDER, image_names=names, options=reader)
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = long_side
    ext.sift.max_num_features = 8192
    pycolmap.extract_features(db, image_dir, image_names=names, camera_mode=pycolmap.CameraMode.PER_FOLDER,
                              reader_options=reader, extraction_options=ext)
    progress(0.2)
    match = pycolmap.FeatureMatchingOptions()
    match.num_threads = 1
    verify = pycolmap.TwoViewGeometryOptions()
    verify.ransac.random_seed = 0
    if multi_cam and len(names) <= 150:  # cross-video pairs need exhaustive matching
        pycolmap.match_exhaustive(db, matching_options=match, verification_options=verify)
    else:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = 12
        pairing.quadratic_overlap = True
        pycolmap.match_sequential(db, matching_options=match, pairing_options=pairing, verification_options=verify)
    progress(0.45)
    # Default COLMAP init first; walking-forward footage (corridors, streets) has little parallax and
    # needs a smaller initial triangulation angle, so relax step by step until most frames register.
    best = None
    for attempt, (tri, fwd) in enumerate([(16.0, 0.95), (4.0, 0.995), (2.0, 0.999)]):
        opts = pycolmap.IncrementalPipelineOptions()
        opts.random_seed = 0
        opts.num_threads = 1
        opts.min_model_size = 3
        opts.mapper.init_min_tri_angle = tri
        opts.mapper.init_max_forward_motion = fwd
        opts.mapper.init_min_num_inliers = 100 if attempt == 0 else 50
        reg = [0]

        def on_image():
            reg[0] += 1
            progress(0.45 + 0.55 * min(1.0, reg[0] / len(names)))

        out = work / f"sparse{attempt}"
        out.mkdir(exist_ok=True)
        recs = pycolmap.incremental_mapping(db, image_dir, out, opts, next_image_callback=on_image)
        for r in recs.values():
            if best is None or r.num_reg_images() > best.num_reg_images():
                best = r
        if best is not None and best.num_reg_images() >= 0.8 * len(names):
            return best
    # Walking mixed with turning on the spot breaks incremental SfM into fragments at every turn (no parallax to
    # triangulate the next image). Global SfM (GLOMAP) solves all rotations, then all positions, from the whole
    # view graph at once and keeps such videos in one model (hostel test video, balanced: 43 -> 92 of 161 frames).
    progress(0.95, "Incremental SfM fragmented; trying global SfM (GLOMAP)")
    opts = pycolmap.GlobalPipelineOptions()
    opts.random_seed = 0
    opts.num_threads = 1
    (work / "global").mkdir(exist_ok=True)
    for r in pycolmap.global_mapping(db, image_dir, work / "global", opts).values():
        keep_connected(r)
        if best is None or r.num_reg_images() > best.num_reg_images():
            best = r
    return best  # None when nothing could be reconstructed


def keep_connected(rec, min_shared=10):
    """Deregister frames outside the largest group linked by >= min_shared common 3D points.

    Global SfM can register small groups whose points are seen only within the group; nothing then ties their
    position to the rest and they float away (10^3-10^7 scene units on the hostel video)."""
    from collections import Counter
    from itertools import combinations

    shared = Counter()
    for p in rec.points3D.values():
        shared.update(combinations(sorted({el.image_id for el in p.track.elements}), 2))
    ids = [i for i, im in rec.images.items() if im.has_pose]
    root = {i: i for i in ids}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for (a, b), n in shared.items():
        if n >= min_shared:
            root[find(a)] = find(b)
    if not ids:
        return rec
    main = Counter(find(i) for i in ids).most_common(1)[0][0]
    for i in ids:
        if find(i) != main:
            rec.deregister_frame(rec.images[i].frame_id)
    return rec


def camera_of(rec, image):
    cam = rec.cameras[image.camera_id]
    f, cx, cy, k = cam.params[:4] if cam.model_name == "SIMPLE_RADIAL" else (*cam.params[:3], 0.0)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    T = np.eye(4)
    T[:3] = image.cam_from_world().matrix()
    return K, np.array([k, 0, 0, 0], float), T, (cam.width, cam.height)


def undistort(img, K, dist, nearest=False):
    if not dist.any():
        return img
    return cv2.undistort(img, K, dist) if not nearest else cv2.remap(
        img, *cv2.initUndistortRectifyMap(K, dist, None, K, img.shape[1::-1], cv2.CV_32FC1), cv2.INTER_NEAREST)


# ---------------------------------------------------------------- depth alignment
def align_depth(disp, K, T, image, rec):
    """Fit metric_inv_depth = a*disp + b to SfM points seen in this image (robust, iterative)."""
    pts = [(p.xy, rec.points3D[p.point3D_id].xyz) for p in image.points2D if p.has_point3D()]
    if len(pts) < 20:
        return None, None
    uv = np.array([p[0] for p in pts])
    X = np.array([p[1] for p in pts])
    z = (X @ T[:3, :3].T + T[:3, 3])[:, 2]
    h, w = disp.shape
    u, v = np.clip(uv[:, 0].astype(int), 0, w - 1), np.clip(uv[:, 1].astype(int), 0, h - 1)
    d, y = disp[v, u], 1.0 / np.maximum(z, 1e-6)
    keep = z > 0
    for _ in range(4):
        A = np.stack([d[keep], np.ones(keep.sum())], 1)
        (a, b), *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        r = np.abs(a * d + b - y)
        keep = (z > 0) & (r < 2.5 * 1.4826 * np.median(r[keep]) + 1e-9)
        if keep.sum() < 15:
            return None, None
    if a <= 0:
        return None, None
    pred = 1.0 / np.maximum(a * d[keep] + b, 1e-6)
    return (a, b), float(np.median(np.abs(pred - z[keep]) / z[keep]))


def to_depth(disp, ab, far):
    a, b = ab
    inv = a * disp + b
    return clean_depth(np.where(inv > 1e-6, 1.0 / np.maximum(inv, 1e-6), 0), far)


def clean_depth(depth, far):
    depth = depth.astype(np.float32)
    depth[depth > far] = 0
    # remove "flying pixels" on depth discontinuities
    k = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(depth, k) - cv2.erode(depth, k)) > 0.08 * depth
    depth[edge] = 0
    return depth


# ---------------------------------------------------------------- fusion + voting
# Open3D preallocates every block (16^3 voxels x 5 floats = 80 KB), doubles the grid when it runs out, and mesh
# extraction needs ~64 KB more per block. A fixed 100k grid (8 GB up front, 16 GB after one doubling) froze a
# 15 GB laptop that had ~6 GB free.
BLOCK_BYTES = (80 + 64) * 1024
BLOCK_CAP = 40_000


def free_ram():
    """Bytes of RAM available to this process now, or None where unknown."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "pf", "apf", "virt", "avirt", "aext")]
        s = Status(size=ctypes.sizeof(Status))
        return s.avail if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    try:
        return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    except (OSError, TypeError):
        return None


def block_budget():
    """TSDF blocks that fit in 60 % of the free RAM (grid + mesh extraction), capped at BLOCK_CAP."""
    free = free_ram()
    return BLOCK_CAP if free is None else int(min(BLOCK_CAP, max(2000, 0.6 * free / BLOCK_BYTES)))


def touched_blocks(frames, voxel, far):
    """Exact number of TSDF blocks integrating `frames` allocates: Open3D's own touch test, run on a 1-block grid."""
    o3c = o3d.core
    probe = o3d.t.geometry.VoxelBlockGrid(("tsdf",), (o3c.float32,), (1,), voxel, 16, 1, o3c.Device("CPU:0"))
    keys = []
    for f in frames:
        b = probe.compute_unique_block_coordinates(o3d.t.geometry.Image(o3c.Tensor(f["depth"])),
                                                   o3c.Tensor(f["K"], o3c.float64), o3c.Tensor(f["T"], o3c.float64),
                                                   1.0, far).numpy().astype(np.int64) + (1 << 20)
        keys.append(np.unique((b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2]))
    return len(np.unique(np.concatenate(keys))) if keys else 0


def fit_voxel(frames, voxel, far, budget=None):
    """Coarsen `voxel` until the scene fits the block budget (block count scales as surface area / voxel^2)."""
    budget = budget or block_budget()
    n = touched_blocks(frames, voxel, far)
    while n > budget:
        voxel *= max(1.1, (n / budget) ** 0.5)
        n = touched_blocks(frames, voxel, far)
    return voxel, n


def tsdf(frames, voxel, far, blocks=BLOCK_CAP):
    """Hashed voxel-block TSDF (Open3D tensor API; the legacy ScalableTSDFVolume returns empty meshes in 0.20)."""
    o3c = o3d.core
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32),
                                        (1, 1, 3), voxel, 16, blocks + 64, o3c.Device("CPU:0"))
    for f in frames:
        K = o3c.Tensor(f["K"], o3c.float64)
        E = o3c.Tensor(f["T"], o3c.float64)
        D = o3d.t.geometry.Image(o3c.Tensor(f["depth"]))
        C = o3d.t.geometry.Image(o3c.Tensor(f["rgb"].astype(np.float32) / 255.0))
        blocks = vbg.compute_unique_block_coordinates(D, K, E, 1.0, far)
        vbg.integrate(blocks, D, C, K, K, E, 1.0, far)
        yield vbg


MIN_VIEWS = 2.0  # TSDF weight = number of observations; 2 drops single-view noise and unmasked movers


def extract(vbg):
    mesh = vbg.extract_triangle_mesh(weight_threshold=MIN_VIEWS).to_legacy()
    pcd = vbg.extract_point_cloud(weight_threshold=MIN_VIEWS).to_legacy()
    if len(mesh.triangles) == 0:
        raise RuntimeError("Fusion produced no surface: depth could not be made consistent across frames.")
    return mesh, pcd


def clean_mesh(mesh, max_tris):
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    tri_cluster, n_tri, _ = mesh.cluster_connected_triangles()
    n_tri = np.asarray(n_tri)
    if len(n_tri):
        mesh.remove_triangles_by_mask(n_tri[np.asarray(tri_cluster)] < max(200, 0.01 * n_tri.max()))
        mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > max_tris:
        mesh = mesh.simplify_quadric_decimation(max_tris)
    mesh.compute_vertex_normals()
    return mesh


def render_mesh(mesh, views):
    """Vertex-colour renders of the mesh from pinhole cameras [(K, T_cam_from_world, w, h)] -> [(rgb float, hit mask)].

    Open3D ray casting: no GPU or window needed. Unhit pixels stay black (holes count against the mesh)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    F, C = np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors)
    out = []
    for K, T, w, h in views:
        T64 = o3d.core.Tensor(np.ascontiguousarray(T, np.float64))
        hit = scene.cast_rays(scene.create_rays_pinhole(o3d.core.Tensor(np.asarray(K, np.float64)), T64, w, h))
        tri, uv = hit["primitive_ids"].numpy(), hit["primitive_uvs"].numpy()
        ok = tri != scene.INVALID_ID
        f, u, v = F[tri[ok]], uv[ok][:, :1], uv[ok][:, 1:]
        img = np.zeros((h, w, 3))
        img[ok] = (1 - u - v) * C[f[:, 0]] + u * C[f[:, 1]] + v * C[f[:, 2]]  # barycentric (Embree convention)
        out.append((img, ok))
    return out


def vote(points, colors, frames, voxel):
    """Multi-view, occlusion-aware, confidence-weighted label voting for every 3D point.

    Also returns photometric agreement (PSNR of reconstructed colour vs. source pixels) as a realism metric.
    """
    n, G = len(points), len(NAMES)
    votes = np.zeros(n * G, np.float64)
    seen = np.zeros(n, np.int32)
    sq_err, n_err = 0.0, 0
    for f in frames:
        K, T, depth = f["K"], f["T"], f["depth"]
        h, w = depth.shape
        Xc = points @ T[:3, :3].T + T[:3, 3]
        z = Xc[:, 2]
        front = z > 1e-6
        u = np.full(n, -1)
        v = np.full(n, -1)
        u[front] = np.round(K[0, 0] * Xc[front, 0] / z[front] + K[0, 2]).astype(int)
        v[front] = np.round(K[1, 1] * Xc[front, 1] / z[front] + K[1, 2]).astype(int)
        idx = np.flatnonzero(front & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        D = depth[v[idx], u[idx]]
        vis = (D > 0) & (np.abs(z[idx] - D) < np.maximum(3 * voxel, 0.05 * D))  # occlusion test
        idx, uu, vv = idx[vis], u[idx][vis], v[idx][vis]
        lab, conf = f["label"][vv, uu].astype(np.int64), f["conf"][vv, uu].astype(np.float64)
        votes += np.bincount(idx * G + lab, weights=conf, minlength=n * G)
        seen[idx] += 1
        diff = colors[idx] - f["rgb"][vv, uu] / 255.0
        sq_err += float((diff ** 2).sum())
        n_err += diff.size
    votes = votes.reshape(n, G)
    total = votes.sum(1)
    label = votes.argmax(1).astype(np.uint8)
    conf = np.where(total > 0, votes.max(1) / np.maximum(total, 1e-9), 0).astype(np.float32)
    label[total == 0] = 0
    mse = sq_err / max(n_err, 1)
    return label, conf, seen, float(10 * np.log10(1.0 / max(mse, 1e-10)))


# ---------------------------------------------------------------- gravity / scale
def gravity_transform(points, labels, frames, voxel, camera_height=None):
    """Similarity transform putting the ground at y=0 with +Y up (optionally metric via camera height)."""
    up = -np.mean([f["T"][1, :3] for f in frames], axis=0)  # image "down" is +y in camera frame
    up /= np.linalg.norm(up)
    ground = points[np.isin(labels, GROUND)]
    ground_found = False
    if len(ground) > 2000:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ground))
        (a, b, c, d), inl = pcd.segment_plane(3 * voxel, 3, 500)
        nrm = np.array([a, b, c])
        if nrm @ up < 0:
            nrm = -nrm
        if nrm @ up > np.cos(np.radians(30)) and len(inl) > 0.3 * len(ground):
            up, ground_found = nrm, True
    # rotation taking `up` to +Y (Rodrigues)
    y = np.array([0.0, 1.0, 0.0])
    axis, c = np.cross(up, y), up @ y
    s = np.linalg.norm(axis)
    if s < 1e-8:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
    P = points @ R.T
    cams = np.array([(-f["T"][:3, :3].T @ f["T"][:3, 3]) @ R.T for f in frames])
    floor_y = np.percentile(P[np.isin(labels, GROUND)][:, 1], 50) if ground_found else np.percentile(P[:, 1], 1)
    t = -np.array([cams[:, 0].mean(), floor_y, cams[:, 2].mean()])
    scale = 1.0
    if camera_height and ground_found:
        h = np.median(cams[:, 1] + t[1])
        if h > 1e-6:
            scale = camera_height / h
    S = np.eye(4)
    S[:3, :3] = scale * R
    S[:3, 3] = scale * t
    return S, scale, ground_found


def instances(points, labels, voxel):
    """3D object instances: DBSCAN per 'thing' class -> axis-aligned boxes."""
    objs = []
    for cls in THINGS:
        m = labels == cls
        if m.sum() < 50:
            continue
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[m])).voxel_down_sample(2 * voxel)
        P = np.asarray(pcd.points)
        if len(P) < 30:
            continue
        ids = np.asarray(pcd.cluster_dbscan(eps=4 * voxel, min_points=10))
        for k in range(ids.max() + 1):
            Q = P[ids == k]
            if len(Q) < 30:
                continue
            lo, hi = np.percentile(Q, 2, 0), np.percentile(Q, 98, 0)
            objs.append({"id": len(objs), "class_id": int(cls), "class": NAMES[cls], "points": int(len(Q)),
                         "center": ((lo + hi) / 2).round(4).tolist(), "size": (hi - lo).round(4).tolist()})
    return objs
