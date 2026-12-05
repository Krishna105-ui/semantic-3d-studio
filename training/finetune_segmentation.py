"""Fine-tune / evaluate the Mask2Former semantic segmenter used by the engine.

Dataset layout (ADE20K release format, also what scripts produce for custom data):
    <root>/images/{training,validation}/*.jpg
    <root>/annotations/{training,validation}/*.png   # uint8, 0 = ignore, k = class k-1 of the model

Get ADE20K (indoor+outdoor, 150 classes, research use):
    http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
Other datasets (Cityscapes, Mapillary Vistas, ScanNet++ 2D) must first be remapped to the 150 ADE ids
(or pass --num-labels/--id2label for a new head; the engine maps names to its 20 map classes automatically).

Examples:
    python training/finetune_segmentation.py --data ADEChallengeData2016 --eval-only
    python training/finetune_segmentation.py --data my_site --epochs 10 --out models/seg-mysite
    # then: python -m s3d --seg-model models/seg-mysite ...   (or the "Advanced" field in the dashboard)
"""
import argparse
import sys
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

BASE = "facebook/mask2former-swin-tiny-ade-semantic"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from s3d.classes import NAMES, ade_to_group  # noqa: E402  (20 map classes used by the 3D engine)


class SegFolder(Dataset):
    def __init__(self, root: Path, split: str, size: int, train: bool):
        self.images = sorted((root / "images" / split).glob("*.jpg"))
        self.ann = root / "annotations" / split
        if not self.images:
            raise SystemExit(f"no images in {root / 'images' / split}")
        self.size, self.train = size, train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = Image.open(self.images[i]).convert("RGB")
        seg = Image.open(self.ann / (self.images[i].stem + ".png"))
        if self.train:
            # random scale (short side), random size x size crop (pad = ignore), flip, mild colour jitter
            s = self.size * random.uniform(0.75, 1.5) / min(img.size)
            wh = (max(self.size, round(img.width * s)), max(self.size, round(img.height * s)))
            img, seg = img.resize(wh, Image.BILINEAR), seg.resize(wh, Image.NEAREST)
            x, y = random.randint(0, wh[0] - self.size), random.randint(0, wh[1] - self.size)
            box = (x, y, x + self.size, y + self.size)
            img, seg = img.crop(box), seg.crop(box)
            if random.random() < 0.5:
                img, seg = ImageOps.mirror(img), ImageOps.mirror(seg)
            arr = np.asarray(img).astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
            return arr.clip(0, 255).astype(np.uint8), np.asarray(seg, dtype=np.uint8)
        return np.asarray(img), np.asarray(seg, dtype=np.uint8)


class Collate:
    """Picklable collate (DataLoader workers are spawned processes on Windows)."""

    def __init__(self, proc):
        self.proc = proc

    def __call__(self, batch):
        return self.proc(images=[x for x, _ in batch], segmentation_maps=[y for _, y in batch], return_tensors="pt")


def confusion(pred, gt, n):
    """gt uses ADE convention (0 ignore, k -> class k-1)."""
    m = gt > 0
    return np.bincount((gt[m].astype(np.int64) - 1) * n + pred[m], minlength=n * n).reshape(n, n)


def scores(conf):
    tp = np.diag(conf).astype(float)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    present = conf.sum(1) > 0
    return {"mIoU": float(iou[present].mean()), "pixel_acc": float(tp.sum() / max(conf.sum(), 1))}, iou


@torch.inference_mode()
def evaluate(model, proc, ds, device, limit=None):
    """150-class ADE mIoU and mIoU over the engine's 20 map classes (what the 3D map actually uses)."""
    model.eval()
    n = model.config.num_labels
    lut = ade_to_group(model.config.id2label)
    g = len(NAMES)
    conf, gconf = np.zeros((n, n), np.int64), np.zeros((g, g), np.int64)
    for i in range(min(len(ds), limit or len(ds))):
        img, gt = ds[i]
        x = proc(images=img, return_tensors="pt").to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            out = model(**x)
        pred = proc.post_process_semantic_segmentation(out, target_sizes=[gt.shape])[0].cpu().numpy()
        conf += confusion(pred, gt, n)
        m = gt > 0
        gconf += np.bincount(lut[gt[m].astype(np.int64) - 1] * g + lut[pred[m]], minlength=g * g).reshape(g, g)
    s, iou = scores(conf)
    gs, giou = scores(gconf)
    s.update({"map_mIoU": gs["mIoU"], "map_pixel_acc": gs["pixel_acc"],
              "map_class_IoU": {NAMES[k]: round(float(giou[k]), 4) for k in range(g) if gconf[k].sum() > 0}})
    return s, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--out", type=Path, default=Path("models/seg-finetuned"))
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (effective batch = batch*accum)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2, help="data-loading processes (image decode/augment is CPU-bound)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ADE: 0 -> ignore. Network input is size x size (the HF default for these checkpoints is 384).
    proc = AutoImageProcessor.from_pretrained(a.model, do_reduce_labels=True, size={"height": a.size, "width": a.size})
    model = Mask2FormerForUniversalSegmentation.from_pretrained(a.model).to(device)
    val = SegFolder(a.data, "validation", a.size, train=False)
    if a.eval_only:
        t0 = time.time()
        s, _ = evaluate(model, proc, val, device, a.eval_limit or None)
        s["seconds"] = round(time.time() - t0)
        return print(json.dumps(s))

    train = SegFolder(a.data, "training", a.size, train=True)
    dl = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=Collate(proc),
                    persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "encoder" in n], "lr": a.lr / 10},  # pretrained backbone
        {"params": [p for n, p in model.named_parameters() if "encoder" not in n], "lr": a.lr},
    ], weight_decay=0.05)
    total = a.max_steps or a.epochs * len(dl) // a.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr / 10, a.lr], total_steps=max(total, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, step, history = -1.0, 0, []
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        model.train()
        t0, losses = time.time(), []
        for i, batch in enumerate(dl):
            batch = {k: (v.to(device) if torch.is_tensor(v) else [t.to(device) for t in v]) for k, v in batch.items()}
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(**batch).loss / a.accum
            scaler.scale(loss).backward()
            losses.append(loss.item() * a.accum)
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 20 == 0:
                    print(f"epoch {epoch} step {step}/{total} loss {np.mean(losses[-20 * a.accum:]):.4f}", flush=True)
                if step >= total:
                    break
        s, _ = evaluate(model, proc, val, device, a.eval_limit or None)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **s, "seconds": round(time.time() - t0)})
        print(json.dumps(history[-1]), flush=True)
        if s["mIoU"] > best:
            best = s["mIoU"]
            model.save_pretrained(a.out); proc.save_pretrained(a.out)
        if step >= total:
            break
    (a.out / "training_history.json").write_text(json.dumps(history, indent=1))
    print(f"best val mIoU {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
