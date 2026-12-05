"""Camera-trajectory accuracy of a job against TUM RGB-D motion-capture ground truth (CC BY 4.0 dataset).

    python tools/eval_trajectory.py to-mp4 TUM_SEQ_DIR video.mp4     rgb/*.png in rgb.txt order -> 30 fps MP4
    python tools/eval_trajectory.py ate TUM_SEQ_DIR JOB_OUT_DIR       ATE after Sim(3) alignment, as JSON
    python tools/eval_trajectory.py selftest

ATE = RMSE of camera centres after the best similarity transform (Umeyama), the standard monocular protocol
(`evo_ape tum gt.txt est.txt -as`), plus the camera rotation error after the best global rotation (positions say
little about turn-in-place videos, and fix the alignment poorly there). Written in numpy because evo is GPL-3.0.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def umeyama(src, dst):
    """s, R, t minimising sum |dst - (s R src + t)|^2 (Umeyama 1991). src, dst: (N, 3)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def read_list(path):
    """TUM text file -> (timestamps, rows of the remaining columns)."""
    rows = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def to_mp4(seq, dst, fps=30):
    import cv2

    _, files = read_list(Path(seq) / "rgb.txt")
    first = cv2.imread(str(Path(seq) / files[0][0]))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, first.shape[1::-1])
    for (f,) in files:
        out.write(cv2.imread(str(Path(seq) / f)))
    out.release()
    print(f"{len(files)} frames -> {dst}")


def ate(seq, job, max_dt=0.02):
    t_rgb, _ = read_list(Path(seq) / "rgb.txt")
    t_gt, gt = read_list(Path(seq) / "groundtruth.txt")
    gt = np.array(gt, float)
    est, ref, r_est, r_ref = [], [], [], []
    for c in json.loads((Path(job) / "annotations.json").read_text())["cameras"]:
        t = t_rgb[int(Path(c["frame"]).stem)]  # keyframe name = video frame index = rgb.txt row
        k = np.argmin(np.abs(t_gt - t))
        if abs(t_gt[k] - t) <= max_dt:
            W = np.array(c["world_from_camera"])
            est.append(W[:3, 3])
            ref.append(gt[k, :3])
            r_est.append(W[:3, :3] / np.cbrt(np.linalg.det(W[:3, :3])))  # strip the map's metric scale
            r_ref.append(Rotation.from_quat(gt[k, 3:7]).as_matrix())  # TUM: qx qy qz qw, world_from_camera
    est, ref = np.array(est), np.array(ref)
    if len(est) < 3:
        raise SystemExit(f"only {len(est)} cameras matched ground truth within {max_dt}s")
    s, R, t = umeyama(est, ref)
    err = np.linalg.norm(ref - (s * est @ R.T + t), axis=1)
    path = np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
    U, _, Vt = np.linalg.svd(sum(Rg @ Re.T for Re, Rg in zip(r_est, r_ref)))  # chordal mean of R_gt R_est^T
    Ra = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rot = [np.degrees(Rotation.from_matrix(Rg.T @ Ra @ Re).magnitude()) for Re, Rg in zip(r_est, r_ref)]
    return {"cameras_matched": len(est), "ate_rmse_m": round(float(np.sqrt((err ** 2).mean())), 4),
            "ate_median_m": round(float(np.median(err)), 4), "ate_max_m": round(float(err.max()), 4),
            "rot_err_median_deg": round(float(np.median(rot)), 2), "rot_err_max_deg": round(float(np.max(rot)), 2),
            "gt_path_length_m": round(float(path), 3), "sim3_scale": round(float(s), 4)}


def selftest():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R0 = q * np.sign(np.linalg.det(q))
    Y = 2.5 * X @ R0.T + [1, -2, 3]
    s, R, t = umeyama(X, Y)
    assert abs(s - 2.5) < 1e-9 and np.allclose(R, R0) and np.allclose(t, [1, -2, 3]), (s, R, t)
    print("selftest ok")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["help"]
    if cmd == "to-mp4":
        to_mp4(*args)
    elif cmd == "ate":
        print(json.dumps(ate(*args), indent=1))
    elif cmd == "selftest":
        selftest()
    else:
        print(__doc__)
