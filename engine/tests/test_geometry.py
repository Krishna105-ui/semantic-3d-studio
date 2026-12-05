"""Synthetic checks for the geometry core: python -m pytest engine/tests  (or python engine/tests/test_geometry.py)"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s3d import geometry as geo  # noqa: E402
from s3d.classes import NAMES  # noqa: E402

K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
H, W = 240, 320


def wall_scene(z0=2.0):
    """Fronto-parallel wall at depth z0 seen by an identity camera."""
    rng = np.random.default_rng(0)
    uv = rng.uniform([0, 0], [W - 1, H - 1], (200, 2))
    X = np.c_[(uv[:, 0] - 160) / 300 * z0, (uv[:, 1] - 120) / 300 * z0, np.full(200, z0)]
    return uv, X


def test_align_depth_recovers_affine_inverse_depth():
    uv, X = wall_scene()
    pts = {i: NS(xyz=x) for i, x in enumerate(X)}
    image = NS(points2D=[NS(xy=u, point3D_id=i, has_point3D=lambda: True) for i, u in enumerate(uv)])
    disp = np.full((H, W), (1 / 2.0 - 0.1) / 0.5, np.float32)  # network output with a=0.5, b=0.1
    (a, b), err = geo.align_depth(disp, K, np.eye(4), image, NS(points3D=pts))
    depth = geo.to_depth(disp, (a, b), far=10)
    assert err < 1e-3 and abs(np.median(depth[depth > 0]) - 2.0) < 1e-3


def test_vote_respects_occlusion_and_confidence():
    floor, wall = NAMES.index("floor"), NAMES.index("wall")
    label = np.full((H, W), wall, np.uint8)
    frame = dict(K=K, T=np.eye(4), depth=np.full((H, W), 2.0, np.float32), label=label,
                 conf=np.full((H, W), 0.9, np.float32), rgb=np.zeros((H, W, 3), np.uint8))
    pts = np.array([[0, 0, 2.0], [0, 0, 4.0], [0, 0, -1.0]])  # visible, occluded, behind camera
    lab, conf, seen, _ = geo.vote(pts, np.zeros((3, 3)), [frame], voxel=0.01)
    assert lab.tolist() == [wall, 0, 0] and seen.tolist() == [1, 0, 0] and conf[0] == 1.0
    frame2 = dict(frame, label=np.full((H, W), floor, np.uint8), conf=np.full((H, W), 0.3, np.float32))
    lab, conf, _, _ = geo.vote(pts[:1], np.zeros((1, 3)), [frame, frame2], voxel=0.01)
    assert lab[0] == wall and abs(conf[0] - 0.75) < 1e-6  # 0.9 / (0.9 + 0.3)


def test_gravity_puts_ground_at_zero_with_metric_height():
    # camera rolled 90deg about z: its image-down (+y) points along world -x, so world "up" is +x
    R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])  # cam_from_world rotation
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = -R @ np.array([3.0, 0, 0])  # camera 3 units above ground
    rng = np.random.default_rng(1)
    ground = np.c_[np.zeros(5000), rng.uniform(-5, 5, (5000, 2))]
    labels = np.full(5000, NAMES.index("floor"))
    S, scale, found = geo.gravity_transform(ground, labels, [{"T": T}], voxel=0.05, camera_height=1.5)
    g = ground @ S[:3, :3].T + S[:3, 3]
    assert found and abs(scale - 0.5) < 1e-6 and np.abs(g[:, 1]).max() < 1e-6


def test_rotation_pair_recovers_rotation_and_focal():
    from s3d import rotation
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 3)) + [0, 0, 6]                         # points in front of the camera
    th = np.radians(12)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])  # pan 12 deg
    proj = lambda P: P[:, :2] / P[:, 2:] * 400 + [320, 180]          # true focal 400 px
    p, q = proj(X), proj(X @ R.T)
    c = np.array([320.0, 180.0])
    res = [rotation.pair_rotation(p, q, f, c)[1] for f in (300, 400, 500)]
    assert np.argmin(res) == 1
    R_est, r, _ = rotation.pair_rotation(p, q, 400, c)
    assert r < 1e-6 and np.allclose(R_est, R, atol=1e-6)


def test_rotation_focal_search_survives_handheld_translation():
    # A hand-held "turn on the spot" also moves the camera a little. Scored in radians, the residual shrinks as the
    # focal grows, and the search ran to the longest focal tried (2.0 x image size on every phone test video).
    from s3d import rotation
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 3)) * [3, 2, 1.5] + [0, 0, 6]
    th = np.radians(3)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    proj = lambda P: P[:, :2] / P[:, 2:] * 400 + [320, 180]
    p = proj(X) + rng.normal(0, 1.0, (400, 2))
    q = proj(X @ R.T + [0.15, 0.05, 0.1]) + rng.normal(0, 1.0, (400, 2))  # 3 deg pan + ~19 cm of hand motion
    focals = np.linspace(200, 800, 61)
    best = focals[np.argmin([rotation.focal_error([(p, q)], f, np.array([320.0, 180.0])) for f in focals])]
    assert abs(best - 400) <= 60, best


def test_keep_connected_drops_frames_without_shared_points():
    import pycolmap
    rec = pycolmap.synthesize_dataset(pycolmap.SyntheticDatasetOptions())  # 10 frames, every pair shares 100 points
    assert geo.keep_connected(rec, min_shared=100).num_reg_images() == 10
    assert geo.keep_connected(rec, min_shared=101).num_reg_images() == 1  # no pair linked: one frame survives


def test_render_mesh_interpolates_vertex_colours():
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector([[-1, -1, 2], [1, -1, 2], [0, 1, 2]]),
                                  o3d.utility.Vector3iVector([[0, 1, 2]]))
    m.vertex_colors = o3d.utility.Vector3dVector(np.eye(3))
    (img, hit), = geo.render_mesh(m, [(K, np.eye(4), W, H)])
    v, u = round(300 * (-1 / 3) / 2 + 120), 160  # centroid (0, -1/3, 2) projected
    assert hit[v, u] and not hit[0, 0]
    assert np.allclose(img[v, u], 1 / 3, atol=0.02) and img[~hit].max() == 0


def test_block_estimate_covers_tsdf_and_fit_voxel_meets_budget():
    T2 = np.eye(4)
    T2[0, 3] = -0.5  # second camera 0.5 m to the side
    frames = [{"K": K, "T": T, "depth": np.full((H, W), 2.0, np.float32), "rgb": np.full((H, W, 3), 128, np.uint8)}
              for T in (np.eye(4), T2)]
    est = geo.touched_blocks(frames, 0.01, 3.0)
    *_, vbg = geo.tsdf(frames, 0.01, 3.0, est)
    used = vbg.hashmap().size()
    assert used == est, (used, est)  # exact, so the preallocated grid never overflows and doubles
    voxel, n = geo.fit_voxel(frames, 0.01, 3.0, budget=est // 4)
    assert voxel > 0.01 and n <= est // 4
    assert geo.free_ram() > 0 and 2000 <= geo.block_budget() <= geo.BLOCK_CAP


def test_floorplan_shows_walls_over_floor_and_georeferences_pixels(tmp_path=None):
    import tempfile

    import cv2
    from s3d.classes import PALETTE
    from s3d.export import write_floorplan
    out = Path(tmp_path or tempfile.mkdtemp())
    g = np.stack(np.meshgrid(np.linspace(0, 4, 81), np.linspace(0, 3, 61)), -1).reshape(-1, 2)  # 4 x 3 m room
    floor = np.c_[g[:, 0], np.zeros(len(g)), g[:, 1]]
    wall = np.c_[np.zeros(400), np.linspace(0, 2.5, 400), np.linspace(0, 3, 400)]  # x = 0 wall, under the ceiling
    ceil = floor + [0, 2.6, 0]
    P = np.r_[floor, wall, ceil]
    L = np.r_[np.full(len(floor), NAMES.index("floor")), np.full(400, NAMES.index("wall")),
              np.full(len(ceil), NAMES.index("ceiling"))].astype(np.uint8)
    ref = write_floorplan(out, P, L, 0.05, "metres (from camera height)")
    img = cv2.cvtColor(cv2.imread(str(out / ref["file"])), cv2.COLOR_BGR2RGB)
    px = lambda x, z: img[int((z - ref["z0"]) / ref["cell"]) + ref["pad_px"], int((x - ref["x0"]) / ref["cell"]) + ref["pad_px"]]
    assert ref["units"] == "m" and (px(0.0, 1.5) == PALETTE[NAMES.index("wall")]).all()  # highest non-ceiling point
    assert (px(2.0, 1.5) == PALETTE[NAMES.index("floor")]).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
