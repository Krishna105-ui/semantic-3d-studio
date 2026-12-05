"""Build the portable, runnable model folder: engine code + every model's weights + setup/run scripts.

    engine\\.venv\\Scripts\\python tools\\make_bundle.py [out_dir]      (default: Semantic3D-Model\\)

Weights are saved as <org>--<name>\\ folders, which s3d.models.local() picks up via S3D_WEIGHTS (run.bat sets it).
Re-running only fills in what is missing.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForUniversalSegmentation  # noqa: E402

from s3d.models import DEPTH_MODEL, POSE_MODEL, PROFILES  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Semantic3D-Model"
weights = out / "weights"

ids = {DEPTH_MODEL}
for p in PROFILES.values():
    ids |= set(p["seg"].values()) | {p["metric_indoor"], p["metric_outdoor"]}
for mid in sorted(ids):
    dst = weights / mid.replace("/", "--")
    if (dst / "model.safetensors").exists():
        continue
    print("saving", mid, flush=True)
    cls = AutoModelForDepthEstimation if "depth" in mid.lower() else AutoModelForUniversalSegmentation  # EoMT too
    AutoImageProcessor.from_pretrained(mid).save_pretrained(dst)
    cls.from_pretrained(mid).save_pretrained(dst)

hf_hub_download(POSE_MODEL, "model.safetensors", local_dir=weights / POSE_MODEL.replace("/", "--"))  # DA3: no HF processor

ft = ROOT / "models" / "seg-ade-ft512"
if ft.exists():
    shutil.copytree(ft, weights / ft.name, dirs_exist_ok=True)

(out / "engine" / "s3d").mkdir(parents=True, exist_ok=True)
for f in (ROOT / "engine" / "s3d").glob("*.py"):
    shutil.copy2(f, out / "engine" / "s3d" / f.name)
for f in ("requirements.txt", "requirements-splat.txt", "requirements-da3.txt"):
    shutil.copy2(ROOT / "engine" / f, out / "engine" / f)
(out / "bin").mkdir(exist_ok=True)
shutil.copy2(ROOT / "frontend" / "src-tauri" / "bin" / "uv.exe", out / "bin" / "uv.exe")
for f in (ROOT / "tools" / "bundle").iterdir():  # cmd's goto/labels are unreliable without CRLF line endings
    (out / f.name).write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))

missing = [d.name for d in weights.iterdir() if not (d / "model.safetensors").exists()]
assert not missing, f"weights without model.safetensors: {missing}"
size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and "runtime" not in f.parts)
print(f"bundle ready: {out}  ({len(list(weights.iterdir()))} models, {size / 2**30:.2f} GB)")
