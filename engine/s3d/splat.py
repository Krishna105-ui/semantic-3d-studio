"""Photorealistic 3D Gaussian Splatting for a finished job (runs in the separate gsplat runtime).

    python -m s3d.splat --out <job output dir> [--iters 7000]

Inputs (written by the main engine): annotations.json (cameras: K, distortion, world_from_camera), frames/, labels/,
points.ply (+ points_labels.u8) used as a dense coloured initialisation.
Outputs: splats.ply (standard 3DGS PLY, SH degree 2), splats_semantic.ply (class colours), splat_labels.u8,
held-out PSNR / SSIM / LPIPS in annotations.json -> metrics.splat.

Robustness: per-frame affine colour correction (exposure / white balance changes), people/animals/sky masked out
of the loss, every 8th frame held out for evaluation only.
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SH_DEGREE = 2   # the web viewer renders up to degree 2
C0 = 0.28209479177387814
HOLDOUT = 8


def emit(**m):
    print(json.dumps(m), flush=True)


def read_ply(path: Path):
    """Minimal binary-little-endian PLY vertex reader (what Open3D writes)."""
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "int": "<i4", "int32": "<i4"}
    with open(path, "rb") as fh:
        header, props, n, element = [], [], 0, None
        while True:
            line = fh.readline().decode("ascii").strip()
            header.append(line)
            if line.startswith("element"):
                element = line.split()[1]
                if element == "vertex":
                    n = int(line.split()[-1])
            elif line.startswith("property") and element == "vertex":
                _, t, name = line.split()
                props.append((name, types[t]))
            elif line == "end_header":
                break
        assert "format binary_little_endian 1.0" in header, "expected binary little-endian PLY"
        return np.frombuffer(fh.read(n * np.dtype(props).itemsize), dtype=props, count=n)


def write_splat_ply(path: Path, means, scales, quats, opac, sh0, shN):
    n = len(means)
    rest = shN.transpose(0, 2, 1).reshape(n, -1)                 # channel-major, like the reference 3DGS code
    cols = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] +
            [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"] +
            [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate([means, np.zeros_like(means), sh0.reshape(n, 3), rest, opac[:, None], scales, quats], 1)
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n%send_header\n" % (
        n, "".join(f"property float {c}\n" for c in cols))
    with open(path, "wb") as fh:
        fh.write(head.encode())
        fh.write(data.astype("<f4").tobytes())


def ssim(a, b):
    """SSIM on [1,3,H,W] tensors (11x11 Gaussian window)."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    w = (g[:, None] * g[None]) / g.sum() ** 2
    w = w.expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean()


def load_views(out: Path, ann, masked):
    views = []
    for c in ann["cameras"]:
        K, dist = np.array(c["K"], np.float64), np.array(c.get("dist", [0, 0, 0, 0]), np.float64)
        img = cv2.imread(str(out / c["frame"]))
        if dist.any():
            img = cv2.undistort(img, K, dist)
        lab = cv2.imread(str(out / c["labels"]), cv2.IMREAD_UNCHANGED) if c.get("labels") else None
        mask = np.ones(img.shape[:2], bool) if lab is None else ~np.isin(lab, masked)
        mask = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        views.append({"rgb": torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                      "mask": torch.from_numpy(mask), "K": torch.tensor(K, dtype=torch.float32),
                      "viewmat": torch.tensor(np.linalg.inv(np.array(c["world_from_camera"])), dtype=torch.float32)})
    return views


def train(out: Path, iters: int, max_init: int, cap_max: int):
    from gsplat import rasterization
    from gsplat.strategy import MCMCStrategy
    from scipy.spatial import cKDTree

    dev = "cuda"
    t0 = time.time()
    ann = json.loads((out / "annotations.json").read_text())
    views = load_views(out, ann, ann.get("masked_classes", []))
    test_idx = list(range(0, len(views), HOLDOUT)) if len(views) >= 16 else []
    train_idx = [i for i in range(len(views)) if i not in test_idx]

    pts = read_ply(out / "points.ply")
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], 1).astype(np.float32)
    rgb = np.stack([pts["red"], pts["green"], pts["blue"]], 1).astype(np.float32) / 255
    rng = np.random.default_rng(0)
    if len(xyz) > max_init:
        keep = rng.choice(len(xyz), max_init, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    d, _ = cKDTree(xyz).query(xyz, k=4)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-7).astype(np.float32)
    cams = np.array([np.array(c["world_from_camera"])[:3, 3] for c in ann["cameras"]])
    scene_scale = float(np.linalg.norm(cams - cams.mean(0), axis=1).max() * 1.1) or float(np.median(dist) * 100)

    n = len(xyz)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(xyz)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(dist))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.5))),  # MCMC's initial opacity
        "sh0": torch.nn.Parameter(torch.tensor((rgb - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n, (SH_DEGREE + 1) ** 2 - 1, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_decay = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / iters))
    # per-frame colour correction (3x3 + bias), training only
    color_fix = torch.nn.Parameter(torch.eye(3, 4, device=dev).repeat(len(views), 1, 1))
    color_opt = torch.optim.Adam([color_fix], lr=1e-3)

    # 3DGS-MCMC: relocates dead Gaussians instead of densify/prune + opacity resets. gsplat 1.5.3's DefaultStrategy
    # never resets opacity (`step % reset_every == 0 & step > 0` is always False; fixed upstream after 1.5.3).
    strategy = MCMCStrategy(cap_max=max(cap_max, n), refine_start_iter=500, refine_stop_iter=int(iters * 0.8),
                            refine_every=100)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state()

    def render(v, deg):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, alpha, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), colors, v["viewmat"][None].to(dev), v["K"][None].to(dev),
            v["rgb"].shape[1], v["rgb"].shape[0], sh_degree=deg, packed=True, near_plane=0.01)
        return img[0], info

    order = rng.permutation(np.repeat(train_idx, math.ceil(iters / len(train_idx))))
    for step in range(iters):
        i = int(order[step])
        v = views[i]
        gt = v["rgb"].to(dev).float() / 255
        m = v["mask"].to(dev)[..., None].float()
        img, info = render(v, min(step // 1000, SH_DEGREE))
        img = img @ color_fix[i, :, :3].T + color_fix[i, :, 3]
        l1 = ((img - gt).abs() * m).sum() / (m.sum() * 3).clamp_min(1)
        loss = 0.8 * l1 + 0.2 * (1 - ssim((img * m).permute(2, 0, 1)[None], (gt * m).permute(2, 0, 1)[None]))
        # MCMC regularisers (gsplat simple_trainer values): fewer, sharper, more opaque Gaussians
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean()
        loss.backward()
        strategy.step_post_backward(params, opts, state, step, info, lr=means_decay.get_last_lr()[0])
        for o in list(opts.values()) + [color_opt]:
            o.step()
            o.zero_grad(set_to_none=True)
        means_decay.step()
        if step % 100 == 0 or step == iters - 1:
            emit(type="progress", stage="splat", stage_progress=round((step + 1) / iters * 0.95, 3),
                 progress=round((step + 1) / iters * 0.95, 3),
                 message=f"Gaussian splatting {step + 1}/{iters} · {len(params['means']):,} splats · loss {loss.item():.4f}")

    metrics = {"iterations": iters, "splats": len(params["means"]), "train_views": len(train_idx),
               "test_views": len(test_idx), "sh_degree": SH_DEGREE}
    if test_idx:
        # a held-out frame's exposure/white balance: mean colour transform of its training neighbours (never fitted
        # on the held-out frame itself), so the score measures geometry + appearance rather than auto-exposure drift
        with torch.no_grad():
            colour = {i: color_fix[[j for j in (i - 1, i + 1) if j in train_idx] or train_idx].mean(0) for i in test_idx}
        metrics.update(evaluate(views, test_idx, render, dev, out, colour))
    metrics["seconds"] = round(time.time() - t0, 1)

    with torch.no_grad():
        P = {k: params[k].detach().cpu().numpy() for k in params}
    quats = P["quats"] / np.linalg.norm(P["quats"], axis=1, keepdims=True)
    write_splat_ply(out / "splats.ply", P["means"], P["scales"], quats, P["opacities"], P["sh0"], P["shN"])
    # semantic splats: label of the nearest labelled fused point, coloured with the class palette
    plab = np.fromfile(out / "points_labels.u8", np.uint8)
    pts_all = np.stack([pts["x"], pts["y"], pts["z"]], 1)
    _, nn = cKDTree(pts_all).query(P["means"], k=1)
    lab = plab[nn]
    lab.tofile(out / "splat_labels.u8")
    pal = np.array([c["color"] for c in ann["legend"]], np.float32) / 255
    write_splat_ply(out / "splats_semantic.ply", P["means"], P["scales"], quats, P["opacities"],
                    ((pal[lab] - 0.5) / C0)[:, None, :], np.zeros_like(P["shN"]))

    ann = json.loads((out / "annotations.json").read_text())  # re-read: never clobber concurrent edits
    ann["metrics"]["splat"] = metrics
    ann["files"] = sorted(set(ann.get("files", [])) | {"splats.ply", "splats_semantic.ply", "splat_labels.u8", "splat_eval.jpg"})
    (out / "annotations.json").write_text(json.dumps(ann, indent=1))
    emit(type="result", splat=metrics)


@torch.no_grad()
def evaluate(views, test_idx, render, dev, out: Path, colour):
    try:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    except Exception:  # lpips is optional
        lp = None
    def score(img, gt, m, acc):
        mse = (((img - gt) ** 2) * m).sum() / (m.sum() * 3).clamp_min(1)
        acc["psnr"].append(float(-10 * torch.log10(mse)))
        a, b = (img * m).permute(2, 0, 1)[None], (gt * m).permute(2, 0, 1)[None]
        acc["ssim"].append(float(ssim(a, b)))
        if lp is not None:
            acc["lpips"].append(float(lp(a * 2 - 1, b * 2 - 1)))

    splat, raw, mesh = ({"psnr": [], "ssim": [], "lpips": []} for _ in range(3))
    tiles = []
    for i in test_idx:
        v = views[i]
        img, _ = render(v, SH_DEGREE)
        gt = v["rgb"].to(dev).float() / 255
        m = v["mask"].to(dev)[..., None].float()
        score(img.clamp(0, 1), gt, m, raw)
        img = (img @ colour[i][:, :3].T + colour[i][:, 3]).clamp(0, 1)
        score(img, gt, m, splat)
        row = [gt, img]
        # the engine's ray-cast render of the textured mesh from the same camera (see __main__: eval/)
        mp = out / "eval" / f"mesh_{i:04d}.png"
        if mp.exists():
            mimg = torch.from_numpy(cv2.cvtColor(cv2.imread(str(mp)), cv2.COLOR_BGR2RGB)).to(dev).float() / 255
            if mimg.shape == gt.shape:
                score(mimg, gt, m, mesh)
                row = [gt, mimg, img]
        if len(tiles) < 4:  # evidence: source frame | mesh render | splat render of the same (held-out) view
            strip = torch.cat(row, 1).mul(255).byte().cpu().numpy()
            tiles.append(cv2.resize(strip, (320 * len(row), round(320 * len(row) * strip.shape[0] / strip.shape[1]))))
    if tiles and len({t.shape[1] for t in tiles}) == 1:
        cv2.imwrite(str(out / "splat_eval.jpg"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = {"heldout_psnr_db": round(float(np.mean(splat["psnr"])), 2), "heldout_ssim": round(float(np.mean(splat["ssim"])), 4),
           "heldout_psnr_raw_db": round(float(np.mean(raw["psnr"])), 2),  # no exposure correction (how earlier runs were scored)
           "heldout_colour": "exposure from neighbouring training frames"}
    if splat["lpips"]:
        res["heldout_lpips"] = round(float(np.mean(splat["lpips"])), 4)
    if len(mesh["psnr"]) == len(test_idx):  # mesh scored on the very same views (it was fused from them, splats were not)
        res.update(mesh_psnr_db=round(float(np.mean(mesh["psnr"])), 2), mesh_ssim=round(float(np.mean(mesh["ssim"])), 4))
        if mesh["lpips"]:
            res["mesh_lpips"] = round(float(np.mean(mesh["lpips"])), 4)
    return res


def main():
    ap = argparse.ArgumentParser(prog="python -m s3d.splat")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--max-init", type=int, default=300_000)
    ap.add_argument("--cap-max", type=int, default=1_000_000, help="Gaussian budget (MCMC); ~2 GB VRAM at 1M")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    try:
        if a.check:
            import gsplat
            return emit(type="check", gsplat=gsplat.__version__, torch=torch.__version__, cuda=torch.cuda.is_available())
        if not torch.cuda.is_available():
            raise RuntimeError("Gaussian splatting needs an NVIDIA GPU (CUDA).")
        torch.manual_seed(0)
        train(a.out, a.iters, a.max_init, a.cap_max)
    except Exception as e:
        traceback.print_exc()
        emit(type="error", message=f"Splatting failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
