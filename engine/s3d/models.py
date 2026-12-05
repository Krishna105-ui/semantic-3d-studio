"""Pretrained networks: EoMT / Mask2Former (semantics), Depth Anything V2 (relative / metric depth) and Depth Anything 3
(multi-view poses + depth fallback), per licence profile."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation,
                          AutoModelForUniversalSegmentation)

from .classes import NAMES, ade_to_group

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# "research": best quality (ADE20K's 150 indoor+outdoor classes). "permissive": only weights/data whose terms are
# friendlier to commercial use (COCO-panoptic semantics; metric depth trained on Hypersim instead of Virtual KITTI 2).
PROFILES = {
    "research": {
        # EoMT-L: 79.9 vs 75.2 (Mask2Former Swin-S) 20-map-class mIoU on 300 ADE20K val images, 0.30 s/frame,
        # 2.1 GB peak VRAM on the RTX 3050 (measured 2026-12-02); fast keeps Swin-T (0.11 s/frame)
        "seg": {"fast": "facebook/mask2former-swin-tiny-ade-semantic",
                "balanced": "tue-mps/ade20k_semantic_eomt_large_512",
                "high": "tue-mps/ade20k_semantic_eomt_large_512"},
        "metric_indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "metric_outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    },
    "permissive": {
        # MIT-tagged EoMT (Mask2Former's weights are CC BY-NC 4.0). 20-map-class mIoU on 300 ADE20K val images:
        # EoMT-S 64.1 (0.04 s/frame), EoMT-B 65.4 (0.07 s) vs Mask2Former Swin-T COCO 62.0 (0.13 s)
        "seg": {"fast": "tue-mps/coco_panoptic_eomt_small_640_2x",
                "balanced": "tue-mps/coco_panoptic_eomt_base_640_2x",
                "high": "tue-mps/coco_panoptic_eomt_base_640_2x"},
        "metric_indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "metric_outdoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",  # max range ~20 m
    },
}
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

# Provenance recorded in every job's annotations.json. Checked 2026-11-30 against the Hugging Face model cards and
# the upstream READMEs (see docs/ARCHITECTURE.md §12 for sources and caveats).
_PROVENANCE = [
    ("eomt", "EoMT code: MIT; HF weight card: MIT (DINOv2 backbone: Apache-2.0)",
     "ADE20K / SceneParsing: CSAIL states its released models are 'for research only'"),
    ("-ade-semantic", "Mask2Former code: MIT; weights: CC BY-NC 4.0 (Mask2Former MODEL_ZOO.md: 'All models ... "
     "are licensed under' CC BY-NC 4.0; the HF card only says 'other')",
     "ADE20K / SceneParsing: CSAIL states its released models are 'for research only'; dataset terms unverified"),
    ("-coco-panoptic", "Mask2Former code: MIT; weights: CC BY-NC 4.0 (Mask2Former MODEL_ZOO.md; non-commercial)",
     "COCO panoptic: annotations CC BY 4.0; images remain under their Flickr licences"),
    ("DA3-BASE", "Apache-2.0 (HF card + official repo ByteDance-Seed/Depth-Anything-3, pinned commit 3d835ec)",
     "training set not itemised on the model card; see the DA3 paper (arXiv 2511.10647)"),
    ("Depth-Anything-V2-Small-hf", "Apache-2.0 (model card + upstream README)",
     "DA-V2 training set (synthetic + pseudo-labelled real images)"),
    ("Metric-Indoor-Small", "Apache-2.0 (declared on the authors' original checkpoint "
     "depth-anything/Depth-Anything-V2-Metric-Hypersim-Small; the -hf conversion card has no tag)",
     "Hypersim: CC BY-SA 3.0"),
    ("Metric-Outdoor-Small", "Apache-2.0 (declared on the authors' original checkpoint "
     "depth-anything/Depth-Anything-V2-Metric-VKITTI-Small; the -hf conversion card has no tag)",
     "Virtual KITTI 2: CC BY-NC-SA 3.0 (non-commercial)"),
]


def provenance(role, model_id):
    for key, weights, data in _PROVENANCE:
        if key in model_id:
            return {"role": role, "model": model_id, "weights_license": weights, "training_data": data}
    return {"role": role, "model": model_id, "weights_license": "user-provided (check its terms)", "training_data": "unknown"}


def local(model_id):
    """Portable bundle: weights live in $S3D_WEIGHTS/<org>--<name>/; otherwise use the HF id (download + cache)."""
    d = os.path.join(os.environ.get("S3D_WEIGHTS", ""), model_id.replace("/", "--"))
    return d if os.environ.get("S3D_WEIGHTS") and os.path.isdir(d) else model_id


class Segmenter:
    """Per-pixel map class + confidence. Confidence = winning class share of total class score."""

    def __init__(self, name: str):
        name = local(name)
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForUniversalSegmentation.from_pretrained(name, dtype=DTYPE).to(DEVICE).eval()
        lut = torch.from_numpy(ade_to_group(self.model.config.id2label)).to(DEVICE)
        # (num_groups, num_ade) one-hot used to sum fine-class scores into map classes
        self.fold = F.one_hot(lut, len(NAMES)).T.to(DTYPE)

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt")
        x = inp["pixel_values"].to(DEVICE, DTYPE)
        if inp.get("patch_offsets"):  # EoMT semantic: overlapping square crops (key is present but empty otherwise)
            out = self.model(pixel_values=x, patch_offsets=inp["patch_offsets"])
            fine = self.proc.post_process_semantic_segmentation(out, [(h, w)], return_segmentation_scores=True)[0]
            group = torch.einsum("gc,chw->ghw", self.fold.float(), fine.segmentation_scores.float())
        else:  # Mask2Former (and unsplit EoMT): class-weighted query masks
            out = self.model(pixel_values=x)
            cls = out.class_queries_logits.softmax(-1)[..., :-1]          # B,Q,C (drop "no object")
            masks = out.masks_queries_logits.sigmoid()                      # B,Q,h,w
            fine = torch.einsum("bqc,bqhw->bchw", cls, masks)
            group = torch.einsum("gc,bchw->bghw", self.fold, fine)
            if hasattr(self.proc, "unpad_image") and self.proc.do_pad:  # EoMT panoptic: zero-padded to a square
                group = F.interpolate(group.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)
                group = self.proc.unpad_image(group, [(h, w)], self.proc.size)[0]
            else:
                group = F.interpolate(group.float(), size=(h, w), mode="bilinear", align_corners=False)[0]
        conf, label = (group / group.sum(0, keepdim=True).clamp_min(1e-6)).max(0)
        return label.byte().cpu().numpy(), conf.cpu().numpy().astype(np.float32)


class DepthModel:
    """Relative inverse depth (default; scale/shift recovered from SfM) or metric depth (metric models)."""

    def __init__(self, name: str = DEPTH_MODEL):
        name = local(name)
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForDepthEstimation.from_pretrained(name, dtype=DTYPE).to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = self.proc(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)
        d = self.model(pixel_values=x).predicted_depth[:, None].float()
        return F.interpolate(d, size=(h, w), mode="bicubic", align_corners=False)[0, 0].cpu().numpy()


POSE_MODEL = "depth-anything/DA3-BASE"


class PoseDepthModel:
    """Depth Anything 3 any-view (Apache-2.0 code + weights): poses, intrinsics and depth for a frame set in one pass.

    Built from DA3's config registry, not its `api.py`, which imports the GPL-3.0 `evo` package."""

    def __init__(self, name: str = POSE_MODEL):
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = local(name)
        weights = os.path.join(path, "model.safetensors") if os.path.isdir(path) else hf_hub_download(name, "model.safetensors")
        self.net = create_object(load_config(MODEL_REGISTRY[name.split("/")[-1].lower()]))  # DA3-BASE -> da3-base
        miss, extra = self.net.load_state_dict({k.removeprefix("model."): v for k, v in load_file(weights).items()},
                                               strict=False)  # the release omits the unused aux-ray head's last convs
        if extra or any("_aux" not in k for k in miss):
            raise RuntimeError(f"{name}: weights do not match DA3's config (missing {miss[:3]}, unexpected {extra[:3]})")
        self.net.to(DEVICE).eval()
        self.prep = InputProcessor()

    @torch.inference_mode()
    def __call__(self, rgbs, res=504):
        """rgbs: list of HxWx3 uint8 (same size) -> depth (N,H,W), conf (N,H,W), cam_from_world (N,4,4), K (N,3,3),
        all at the input resolution."""
        h, w = rgbs[0].shape[:2]
        x, _, _ = self.prep(list(rgbs), None, None, res, "upper_bound_resize")
        x = x.to(DEVICE)[None].float()
        dtype = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else DTYPE
        with torch.autocast(DEVICE, dtype=dtype, enabled=DEVICE == "cuda"):
            out = self.net(x, None, None, [], False, False, "first")  # first frame = world origin
        hp, wp = x.shape[-2:]
        depth = F.interpolate(out["depth"].reshape(-1, 1, hp, wp).float(), (h, w), mode="bilinear")[:, 0]
        conf = F.interpolate(out["depth_conf"].reshape(-1, 1, hp, wp).float(), (h, w), mode="bilinear")[:, 0]
        T = torch.eye(4).repeat(depth.shape[0], 1, 1)
        T[:, :3] = out["extrinsics"][0, :, :3].float().cpu()
        K = out["intrinsics"][0].float().cpu().clone()
        K[:, 0] *= w / wp
        K[:, 1] *= h / hp
        return depth.cpu().numpy(), conf.cpu().numpy(), T.numpy().astype(np.float64), K.numpy().astype(np.float64)


def empty_cache():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
