"""Fallback poses for videos filmed by turning on the spot (room scans, 360° pans).

Pure rotation gives SfM no parallax, so COLMAP cannot triangulate. Here we use the verified matches COLMAP already
computed: per-pair rotation by orthogonal Procrustes on bearing vectors (focal length chosen by grid search),
global rotations by spanning tree + chordal averaging (closes 360° loops), and structure from *metric* monocular
depth with per-frame scales made consistent through the matches. Camera centres are assumed shared; handheld
spins move ~10-30 cm, which shows up as some blur in the fused geometry.
"""
import heapq
import sqlite3
from pathlib import Path

import numpy as np

PAIR = 2147483647
MIN_INLIERS = 30
PANORAMIC, PLANAR_OR_PANORAMIC = 5, 6  # COLMAP TwoViewGeometry configs


def load_matches(db: Path):
    c = sqlite3.connect(str(db))
    names = {i: n for i, n in c.execute("select image_id, name from images")}
    kps = {i: np.frombuffer(d, np.float32).reshape(r, cols)[:, :2]
           for i, r, cols, d in c.execute("select image_id, rows, cols, data from keypoints") if r}
    pairs = []
    for pid, rows, data, config in c.execute("select pair_id, rows, data, config from two_view_geometries where rows >= ?",
                                              (MIN_INLIERS,)):
        j = pid % PAIR
        i = (pid - j) // PAIR
        m = np.frombuffer(data, np.uint32).reshape(rows, 2)
        pairs.append((names[i], names[j], kps[i][m[:, 0]], kps[j][m[:, 1]], config))
    c.close()
    return pairs


def bearings(uv, f, c):
    r = np.c_[(uv - c) / f, np.ones(len(uv))]
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def procrustes(a, b):
    """R minimising |b - R a| (rows are unit vectors)."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def pair_rotation(p, q, f, c):
    a, b = bearings(p, f, c), bearings(q, f, c)
    R = procrustes(a, b)
    err = np.linalg.norm(b - a @ R.T, axis=1)
    keep = err < max(3 * np.median(err), 1e-4)
    R = procrustes(a[keep], b[keep])
    return R, float(np.median(np.linalg.norm(b - a @ R.T, axis=1))), keep


def focal_error(pairs, f, c):
    """Median rotation-fit residual in pixels (angle x focal). Scored in radians it shrinks as f grows, and hand-held
    translation then drove the search to the longest focal tried (2.0 x image size on every phone test video)."""
    return np.median([pair_rotation(p, q, f, c)[1] * f for p, q in pairs])


def project_so3(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def solve(db: Path, names, size):
    """Return ({name: R_cam_from_world}, focal, median residual in radians) for the largest connected set."""
    w, h = size
    c = np.array([w / 2, h / 2])
    pairs = [p for p in load_matches(db) if p[0] in names and p[1] in names]
    pano = [p for p in pairs if p[4] in (PANORAMIC, PLANAR_OR_PANORAMIC)]
    if not pairs:
        return {}, None, None
    # focal from pairs COLMAP itself classified as pure rotation (translation pairs bias it)
    best = sorted(pano if len(pano) >= 5 else pairs, key=lambda p: -len(p[2]))[:20]
    focals = max(w, h) * np.linspace(0.5, 2.0, 61)
    f = focals[np.argmin([focal_error([(p, q) for _, _, p, q, _ in best], fc, c) for fc in focals])]

    edges = {}
    for a, b, p, q, _ in pairs:
        R, res, keep = pair_rotation(p, q, f, c)
        if keep.sum() >= MIN_INLIERS and res < 0.015:  # ~0.9 deg: really consistent with a rotation
            edges[(a, b)] = (R, keep.sum())             # R maps bearings in a to bearings in b
    adj = {}
    for (a, b), (R, n) in edges.items():
        adj.setdefault(a, []).append((b, R, n))
        adj.setdefault(b, []).append((a, R.T, n))
    if not adj:
        return {}, f, None
    # maximum spanning tree from the best-connected frame
    root = max(adj, key=lambda k: sum(n for _, _, n in adj[k]))
    rot, heap = {root: np.eye(3)}, [(-n, root, b, R) for b, R, n in adj[root]]
    heapq.heapify(heap)
    while heap:
        _, a, b, R = heapq.heappop(heap)
        if b in rot:
            continue
        rot[b] = R @ rot[a]
        for nb, R2, n in adj[b]:
            if nb not in rot:
                heapq.heappush(heap, (-n, b, nb, R2))
    # chordal L2 rotation averaging over all edges (spreads loop-closure error)
    for _ in range(30):
        new = {}
        for k in rot:
            acc = sum(n * (R.T @ rot[nb]) for nb, R, n in adj[k] if nb in rot)  # R maps k->nb: R_k = R^T R_nb
            new[k] = project_so3(acc + 1e-9 * rot[k]) if k != root else rot[k]
        rot = new
    res = [np.linalg.norm(project_so3(R @ rot[a] @ rot[b].T) - np.eye(3)) / np.sqrt(2)
           for (a, b), (R, _) in edges.items() if a in rot and b in rot]
    return rot, float(f), float(np.median(res))


def consistent_scales(depths, rot, K, db: Path):
    """Per-frame depth scale s_i so matched pixels agree on distance from the shared centre (log least squares)."""
    names = list(depths)
    idx = {n: i for i, n in enumerate(names)}
    rows, rhs = [], []
    for a, b, p, q, _ in load_matches(db):
        if a not in idx or b not in idx:
            continue
        da, db_ = (sample(depths[a], p) * ray_len(p, K)), (sample(depths[b], q) * ray_len(q, K))
        ok = (da > 0) & (db_ > 0)
        if ok.sum() < MIN_INLIERS:
            continue
        r = np.zeros(len(names))
        r[idx[a]], r[idx[b]] = 1, -1
        rows.append(r)
        rhs.append(np.median(np.log(db_[ok] / da[ok])))
    rows.append(np.ones(len(names)))  # gauge: keep the network's mean metric scale
    rhs.append(0.0)
    log_s, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return dict(zip(names, np.exp(log_s)))


def sample(img, uv):
    h, w = img.shape
    u = np.clip(uv[:, 0].astype(int), 0, w - 1)
    v = np.clip(uv[:, 1].astype(int), 0, h - 1)
    return img[v, u]


def ray_len(uv, K):
    return np.linalg.norm(np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], axis=1)
