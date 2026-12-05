# Semantic 3D Studio

[![CI](https://github.com/Krishna105-ui/semantic-3d-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Krishna105-ui/semantic-3d-studio/actions/workflows/ci.yml)
![Rust](https://img.shields.io/badge/Rust-Tauri%202-orange)
![Python](https://img.shields.io/badge/python-3.11-blue)
![TypeScript](https://img.shields.io/badge/TypeScript-Three.js-3178c6)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turn any indoor or outdoor video (phone, action cam, several cameras of one scene) into a **textured, semantically labelled 3D map**, plus optional **photorealistic Gaussian splats**, using a Rust/Tauri desktop app with a Three.js dashboard.

- **Rust/Tauri backend:** video library, persistent GPU job queue, engine process supervision, one-click runtime installer, exports
- **Python AI engine:**
  - EoMT / Mask2Former semantics (ADE20K, or MIT-tagged EoMT COCO-panoptic in the commercial-friendly profile)
  - COLMAP structure-from-motion, with global SfM (GLOMAP) for videos that mix walking and turning; when SfM cannot scale the depth, a rotation-only solver for true turn-in-place videos and Depth Anything 3 (multi-view poses + depth, Apache-2.0) for everything else
  - Depth Anything V2 depth, aligned to the camera poses
  - TSDF mesh fusion and occlusion-aware multi-view label voting
- **Photoreal add-on:** 3D Gaussian Splatting with gsplat, run in a separate runtime, with held-out-frame quality metrics
- **Dashboard:** upload and manage videos, run and monitor jobs (stages, logs, metrics), explore the 3D map (splats / mesh / points / cameras / objects), measure distances on the surface, install the engine, export everything
- **Exports:**
  - Meshes and point clouds: PLY, OBJ, GLB (photo and semantic colours), LAS 1.4 with classification
  - 3DGS PLY (photo and semantic)
  - `annotations.json` (classes, objects, cameras, metrics, model licences)
  - COLMAP model
  - Top-down semantic floor plan (PNG with scale bar and legend, geo-referenced in `annotations.json`)

Full design, models, datasets, metrics, licences, roadmap and limitations: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Install (end users, Windows)

1. Run `Semantic 3D Studio_0.2.0_x64-setup.exe` (per-user install, no admin rights) or the `.msi`. Both are in `frontend/src-tauri/target/release/bundle/` after a build.
2. Open the app and go to **Engine**, then **Install** the semantic mapping engine. It reuses a CUDA PyTorch already on the PC if there is one; otherwise it downloads Python and PyTorch itself (~3–4 GB). No system Python is required.
3. Optional: **Install** the *Photoreal add-on* (NVIDIA GPU, ~2.5 GB) to enable Gaussian splats.

Scripted / IT installs: `semantic-3d-studio.exe --install-engine`, `--install-splat`, `--check` (the log goes to `%LOCALAPPDATA%\ai.semantic3d.studio\runtime\cli.log`). Runtimes live in `%LOCALAPPDATA%\ai.semantic3d.studio\runtime\`; your videos and maps live in `%APPDATA%\ai.semantic3d.studio\`.

## Develop (Windows)

Prerequisites: Python 3.10–3.12, Node 20+, Rust (`rustup`), the MSVC build tools / WebView2 that Tauri needs, `uv` (`pip install uv`), and an NVIDIA GPU (4 GB is enough; the CPU works but is slow).

```bat
setup.bat         :: engine venv (+ CUDA PyTorch if missing), Python deps, npm packages, engine self-check
run_project.bat   :: starts the app in dev mode
```

Optional splat runtime for development: `uv venv --python 3.10 engine\.splat-venv`, then `uv pip install --python engine\.splat-venv\Scripts\python.exe torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124`, then `uv pip install --python engine\.splat-venv\Scripts\python.exe -r engine\requirements-splat.txt`.

Build the installers: copy `uv.exe` to `frontend\src-tauri\bin\`, then `cd frontend` and run `npm run tauri build`.

## Using it

1. **Library:** *Import videos* or drag files in. Select one video, or several videos of the same scene (multi-camera).
2. Pick a preset:

   | Preset | Keyframes | Resolution | Splat iterations |
   |---|---|---|---|
   | Fast | 30–90 | 640 px | 3k |
   | Balanced | 60–180 | 800 px | 7k |
   | High | 120–300 | 960 px | 15k |

   Options:
   - **Photoreal Gaussian splats** (+2–8 min)
   - **Camera height** (e.g. 1.5 m), which gives the map in metres
   - *Vehicles as moving* for traffic scenes
   - *Commercial-friendly models only* (Advanced)
3. **Jobs:** watch the stages live, with the engine log, quality metrics and, for splats, a held-out-frame comparison image.
4. **3D Viewer:**
   - Splats are shown by default when they were trained.
   - Switch photo / semantic / blend / confidence colouring, filter by class or confidence, and toggle mesh / points / trajectory / objects.
   - Click a keyframe to look through the real camera with the source frame overlaid.
   - Fly with W A S D Q E. Export any format.
   - The *Models & licences* panel lists the weights that produced the map.

Filming tips: move slowly, keep views overlapping, light the scene, and avoid long stretches of blank wall. Walking through a space works best; turning on the spot works too (rotation-only or Depth Anything 3 fallback).

## Engine CLI (headless / scripting)

```bat
cd engine
.venv\Scripts\python -m s3d --video walk.mp4 --out out\walk --preset balanced [--profile permissive] [--camera-height 1.5] [--remove-vehicles] [--seg-model ..\models\seg-mysite]
.splat-venv\Scripts\python -m s3d.splat --out out\walk --iters 7000
.venv\Scripts\python -m s3d --check        :: all dependency versions, GPU
.venv\Scripts\python tests\test_geometry.py :: unit tests
```

## Portable model folder (no app)

`engine\.venv\Scripts\python tools\make_bundle.py` builds `Semantic3D-Model\`. It contains the engine code, the weights of every model the pipeline uses (plus the ADE20K fine-tune) as plain `from_pretrained` folders, `uv.exe`, and two scripts:

- `setup.bat` installs the folder's own Python runtime once. `setup.bat splat` adds the Gaussian-splat add-on.
- `run.bat <video> [options]` runs offline and writes to `output\<video name>\`.

Copy the folder to any Windows PC; see its `README.txt`.

## Training and evaluation (segmentation)

```bat
:: ADE20K: https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip  -> datasets\ADEChallengeData2016
engine\.venv\Scripts\python training\finetune_segmentation.py --data datasets\ADEChallengeData2016 --eval-only --size 512
engine\.venv\Scripts\python training\finetune_segmentation.py --data datasets\ADEChallengeData2016 --size 512 --max-steps 600 --out models\seg-ade-ft512
```

Evaluation reports the 150-class mIoU and the mIoU over the 20 classes the 3D map uses. Logs from the runs on this machine are in `training\runs\`. The best checkpoint loads with `--seg-model` or from the dashboard's *Advanced* field. Your own data goes in ADE20K folder format.

## Test videos

```bat
python tools\get_test_videos.py            :: 15 free-licence clips (720p) -> %USERPROFILE%\Downloads\semantic-3d-mapping-videos
python tools\get_test_videos.py --check    :: only check the links
```

They cover walkthroughs (including several clips of one house, for multi-video jobs), arcs, outdoor scenes, pure turns on the spot and a walk-and-turn in a small room. The script lists each clip's source page and licence. Pexels clips must not be redistributed as-is, so share the script, not the MP4s (Mixkit Free clips may be shared).

## Trajectory accuracy (TUM RGB-D benchmark)

```bat
python tools\eval_trajectory.py to-mp4 datasets\tum\rgbd_dataset_freiburg1_desk datasets\tum\tum_fr1_desk.mp4
:: run a job on the MP4, then:
python tools\eval_trajectory.py ate datasets\tum\rgbd_dataset_freiburg1_desk <job output>
```

Prints ATE (camera-centre RMSE after Sim(3) alignment, the standard monocular protocol) and rotation error against the motion-capture ground truth. Results are in docs/ARCHITECTURE.md §8.

## Checking exports with other software

```bat
blender -b --factory-startup --python tools\verify_blender.py -- <job output> <render dir>
python tools\verify_meshlab.py <job output>   :: needs pip install pymeshlab
python tools\verify_las.py <job output>       :: LAS 1.4 spec checks
```

## Layout

| Path | What it is |
|---|---|
| `frontend/src-tauri/src/lib.rs`, `runtime.rs` | Rust backend and runtime installer |
| `frontend/src/main.ts`, `viewer.ts` | Dashboard and Three.js viewer |
| `engine/s3d/` | Pipeline (`__main__`, `models`, `geometry`, `rotation`, `export`, `classes`, `splat`) |
| `training/` | Segmentation fine-tuning and evaluation, plus run logs |
| `tools/` | Export verification scripts, `eval_trajectory.py` (TUM ATE), `get_test_videos.py`, `make_bundle.py` + `bundle/` (portable model folder) |

## Not in this repository

Datasets (ADE20K, TUM RGB-D), downloaded and fine-tuned model weights, Python
runtimes and build output are large and are fetched or rebuilt by `setup.bat`,
the in-app installer and the commands above.

## License

Code: MIT, see [LICENSE](LICENSE). Model weights and datasets keep their own
licences, listed in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and in each
map's *Models & licences* panel.
