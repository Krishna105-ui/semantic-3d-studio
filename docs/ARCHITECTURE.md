# Semantic 3D Studio — technical design and implementation plan

Video (indoor or outdoor, one or several cameras) → camera poses → dense depth → fused textured mesh and point cloud → per-surface semantic labels → interactive dashboard and standard exports.

Legend: **[built]** = implemented in this repository and tested · **[next]** = planned, see the roadmap (§11).

---

## 1. System overview

```
                ┌────────────────────────── Tauri desktop app ───────────────────────────┐
                │  TypeScript + Three.js dashboard  ⇄ invoke()/events ⇄  Rust backend    │
                │  Library · Jobs · 3D Viewer · Exports       video library, job queue,  │
                │                                             persistence, process mgmt, │
                │                                             export/copy, path security │
                └──────────────────────────────────────────────────┬──────────────────────┘
                                                                   │ spawn: python -m s3d …  then (optional)
                                                                   │ python -m s3d.splat …  in a 2nd runtime
                                                                   │ stdout JSON lines (progress/result/error)
                                                                   ▼
 ┌──────────────────────────── Python GPU engine (engine/s3d) ─────────────────────────────┐
 │ 1 Keyframes   motion-adaptive (phase-correlation shift), sharpest per segment, multi-cam │
 │ 2 Semantics   Mask2Former (ADE20K, 150 cls) → 20 indoor+outdoor map classes + confidence│
 │               → COLMAP masks: ignore sky + people/animals (+vehicles optional)          │
 │ 3 Poses       COLMAP SIFT + sequential/exhaustive matching + incremental SfM + BA       │
 │               relaxed-init retries for forward walking; global SfM (GLOMAP) when the    │
 │               model fragments; if <50 % depth-align: rotation-only for true turns,      │
 │               else Depth Anything 3 multi-view poses + depth (walk-and-turn)            │
 │ 4 Depth       Depth Anything V2 → per-frame robust affine fit to SfM points             │
 │               → scale-consistent depth; flying-pixel / sky / mover removal              │
 │ 5 Fusion      Open3D VoxelBlockGrid TSDF (≥2 views per voxel) → coloured mesh + points  │
 │               grid sized exactly to the scene and to free RAM (voxel coarsened if not)  │
 │ 6 Labelling   occlusion-aware, confidence-weighted multi-view voting per vertex/point   │
 │               gravity alignment (ground plane), optional metric scale, DBSCAN instances │
 │ 7 Export      PLY/OBJ/GLB (RGB + semantic), LAS 1.4 classified, annotations.json,       │
 │               COLMAP model + frames, label maps, floor plan PNG, provenance             │
 │ 8 Splats      (optional) gsplat 3D Gaussian Splatting from the fused cloud: exposure    │
 │               compensation, movers/sky masked, held-out PSNR/SSIM/LPIPS, semantic splats│
 └─────────────────────────────────────────────────────────────────────────────────────────┘
```

Design principles: every model is a pretrained, permissively licensed component behind a small function, so a better model drops in without touching the rest. Each stage reports progress and timing. Each output is a standard format. Each run records quality metrics, so every map comes with numbers showing how far it can be trusted.

## 2. Model and component choices

| Stage | In this repo | Why | Upgrade path (licence must be checked) |
|---|---|---|---|
| Semantic segmentation | **EoMT-L, ADE20K** (`tue-mps/ade20k_semantic_eomt_large_512`, MIT tag) for balanced/high, **Mask2Former Swin-T ADE20K** for fast **[built]**; *permissive* profile: **EoMT-S/B COCO-panoptic** (133 classes, MIT tag) **[built]** | ADE20K's 150 classes cover interiors (wall, floor, bed, cabinet…) *and* streets (road, building, car, tree, sky), so one model handles any video. EoMT-L: +4.7 map-class mIoU over Mask2Former Swin-S on this machine (§8) | OneFormer (MIT); a Cityscapes/Mapillary model for driving footage; open-vocabulary labels via SAM 2 (Apache-2.0) masks + CLIP/SigLIP features (OpenScene / ConceptFusion style) **[next]** |
| Camera poses | **COLMAP 4 via pycolmap** (BSD) incremental SfM with bundle adjustment, then **GLOMAP global SfM** (in pycolmap) when incremental SfM fragments, keeping only frames linked by ≥10 shared points **[built]**. When SfM depth-aligns <50 % of frames: the rotation-only solver if it explains ≥80 % of frames (a true turn on the spot), otherwise **Depth Anything 3** `DA3-BASE` (Apache-2.0 code + weights) multi-view poses + depth, scaled to metres by DA-V2 metric depth **[built]** | Reference-quality SfM; self-calibrates focal length and distortion; global SfM keeps walk-and-turn videos in one model; DA3 is the only Apache-2.0 multi-view model that fits 4 GB (§8) | ALIKED+LightGlue via `colmap.exe`; bundle adjustment of DA3 poses on SIFT tracks; chunked DA3 passes to use every keyframe **[next]** |
| Depth | **Depth Anything V2 Small** (Apache-2.0) **[built]**; Metric Indoor/Outdoor Small for the rotation fallback (Apache-2.0 per the authors' original checkpoints; see §12) | Strong zero-shot relative depth indoors and outdoors; fits a 4 GB GPU | DA-V2 Base/Large are CC-BY-NC-4.0 (research only); Video Depth Anything for temporal consistency; Metric3D v2 for metric depth **[next]** |
| Depth↔pose consistency | Robust per-frame affine fit of inverse depth to SfM tracks (IRLS with MAD rejection) **[built]** | Turns relative network depth into one scale shared by all frames | Joint depth–pose refinement or bundle adjustment over depth scale **[next]** |
| Dense geometry | **Open3D VoxelBlockGrid TSDF** (MIT) **[built]** | Robust averaging of noisy depth; requiring ≥2 observations per voxel suppresses transients | Neural SDF (e.g. NeuS2) for watertight surfaces |
| Semantic 3D fusion | Occlusion-tested, confidence-weighted voting across all keyframes **[built]** | Per-frame segmentation errors are outvoted; confidence = vote share | CRF smoothing on the mesh graph; instance-aware fusion (SAM 2 tracks) **[next]** |
| Photorealistic rendering | **gsplat 1.5.3** (Apache-2.0) 3D Gaussian Splatting **[built]**: initialised from the fused colour cloud, gsplat's **MCMC strategy** (1M-Gaussian cap; 1.5.3's default strategy never resets opacity because of an operator-precedence bug), L1 + SSIM loss + MCMC opacity/scale regularisers, per-frame affine colour correction, movers and sky masked, every 8th frame held out; semantic splats by nearest labelled point. The original Inria 3DGS code is avoided (non-commercial licence) | Splats reproduce view-dependent appearance (reflections, fine texture) that a vertex-coloured mesh cannot | Appearance embeddings per frame; depth-regularised splats; splat-based semantic segmentation **[next]** |
| Viewer | Three.js (MIT) + `@mkkellogg/gaussian-splats-3d` 0.4.7 (MIT) **[built]** | Mesh, points and splats share one scene and camera, so "look through the source camera" works for all of them | WebGPU sort for very large splat sets **[next]** |

## 3. Datasets

Licence summaries are from memory as of writing and must be re-checked before any commercial use. "NC" means non-commercial.

| Purpose | Indoor | Outdoor | Notes |
|---|---|---|---|
| 2D semantic pretraining / fine-tuning | ADE20K (research), ScanNet / ScanNet++ 2D projections (NC terms of use), Hypersim (CC BY-SA 3.0, synthetic) | ADE20K, Cityscapes (NC), Mapillary Vistas research edition (CC BY-NC-SA) | `training/finetune_segmentation.py` consumes the ADE20K folder format; remap other label sets to ADE ids |
| Depth fine-tuning | Hypersim, ScanNet++ (laser-scan GT), NYUv2 | KITTI depth (CC BY-NC-SA 3.0), Virtual KITTI 2, DDAD | Only worth it for one domain (e.g. one building type) |
| Pose / trajectory evaluation | TUM RGB-D (CC BY 4.0), 7-Scenes, ScanNet | KITTI odometry, ETH3D (CC BY-NC-SA 4.0) | ATE/RPE with `evo` |
| Reconstruction evaluation | Replica (research licence), ScanNet++ (laser GT) | Tanks and Temples, ETH3D | Chamfer / F-score vs. GT geometry |
| Rendering evaluation | ScanNet++ DSLR, Mip-NeRF 360 indoor scenes | Mip-NeRF 360 outdoor, Tanks and Temples | Held-out-view PSNR/SSIM/LPIPS |
| 3D semantic evaluation | ScanNet / ScanNet200, ScanNet++ | KITTI-360 (CC BY-NC-SA 3.0) | Map our 20 classes ↔ dataset classes |

## 4. Pipelines

**Preprocessing [built].** Decode with OpenCV, which accepts every format FFmpeg can read and applies the rotation stored in the video. In a first pass, measure global image motion between consecutive frames with phase correlation (plus a time term, so forward walking still yields frames). Split the video into segments of equal accumulated motion, with the count set by the motion and limited to the preset's min/max budget, and keep the sharpest frame of each segment (variance of the Laplacian). Fast pans therefore get more keyframes and static stretches fewer. Drop frames below 25 % of the median sharpness unless that would remove more than 30 % of them. Resize to the preset's long side. Use one COLMAP camera per input video (`PER_FOLDER`), which is what makes multi-camera input work.

**Inference [built].** Run the seven stages in §1. GPU memory is managed per stage: the segmenter is freed before the depth model is loaded, so the whole pipeline fits in 4 GB of VRAM in fp16. COLMAP runs on the CPU.

**Training [built, run on ADE20K].**
- `training/finetune_segmentation.py` does Mask2Former fine-tuning with AMP and gradient accumulation (effective batch 8 on a 4 GB GPU). The pretrained backbone uses a 10× lower learning rate, with a one-cycle schedule, scale and flip augmentation, and seeded runs. Validation reports mIoU and pixel accuracy every epoch and keeps the best checkpoint in Hugging Face format. That folder is passed to the engine with `--seg-model`, or through the dashboard's *Advanced* field.
- Recommended recipe for a domain (your campus, a factory, road scenes):
  1. Label 200–500 frames from your own videos, for example with SAM 2–assisted annotation in CVAT.
  2. Mix them 1:1 with ADE20K samples to avoid catastrophic forgetting.
  3. Train for 10–20 epochs at 512 px.
  4. Accept the checkpoint only if ADE20K validation mIoU drops by less than 1 point and your own validation split improves.
- Results on the real ADE20K data are in §8 (full 2,000-image validation set, before and after fine-tuning).
- 3D Gaussian Splatting is a per-scene optimisation rather than dataset training **[built]**: 3k / 7k / 15k iterations for the fast / balanced / high presets, in the separate splat runtime (Python 3.10, torch 2.4.1+cu124, prebuilt gsplat; no CUDA toolkit or compiler needed).

**Validation.** Every job writes the metrics in §8 to `annotations.json`, and the dashboard shows them. Unit tests in `engine/tests` cover depth alignment, occlusion-aware voting, the gravity/metric transform and the rotation solver. A Rust unit test covers path-escape rejection. `tools/verify_*.py` check the exports with third-party software (§10).

## 5. Handling real-world footage

| Problem | What the pipeline does |
|---|---|
| Moving objects | People and animals (and optionally vehicles) are masked out of SfM features, out of the depth that goes into fusion and out of the splat training loss. TSDF voxels need at least 2 observations, so a passer-by seen once leaves no ghost. Verified on the corridor video: the person walking ahead is absent from both the mesh and the splat renders. |
| Variable lighting / exposure | SIFT is largely invariant to illumination. TSDF colour is a weighted average over views. Dark frames are rejected by the sharpness filter. Splat training learns a per-frame 3×3 colour matrix + bias (exposure / white balance), used for training only. |
| Fast motion and blur | Motion-adaptive keyframe spacing (≈ 8 % image shift between keyframes), sharpest-in-segment selection, blur rejection. |
| Turning on the spot (typical room scans) | SfM has no parallax, so COLMAP labels the pairs panoramic; global SfM may still place the frames, but its points are too poorly triangulated to scale depth. When fewer than half the frames can be depth-aligned and pure rotation explains ≥80 % of them, the fallback **[built]** estimates focal length and pairwise rotations by Procrustes on verified matches, then global rotations (maximum spanning tree + chordal L2 averaging, which closes 360° loops). Structure comes from Depth Anything V2 *metric* depth (indoor or outdoor model chosen from the sky fraction), with per-frame scales made consistent through the matches. Output is in approximate metres. Verified on the classroom test video: 4/66 frames localised before, 64/66 after. |
| Walking mixed with turning (small rooms) | Incremental SfM breaks into fragments at every turn. Global SfM (GLOMAP) solves all rotations and then all positions from the whole view graph at once; frames tied to the main model by fewer than 10 shared 3D points are dropped, because nothing fixes their position. **[built]** When that still leaves under half the frames depth-aligned, **Depth Anything 3** (DA3-BASE) predicts poses, intrinsics and depth for an even subset of keyframes in one pass (as many as fit the GPU: ~40 on 4 GB); the least-confident quarter of each depth map is dropped and the scale comes from DA-V2 metric depth. **[built]** Hostel video: 9 → 39 of 81 frames fused (§8). |
| Forward walking (corridors, streets) | Low parallax makes standard SfM initialisation fail. The engine retries with a progressively smaller initial triangulation angle. This was verified on the corridor test video: 0/41 frames registered before the change, 41/41 after. |
| Sky and far background | Sky has no surface, so it is never fused. Depth beyond 1.5× the 95th-percentile tracked depth is cut. |
| Occlusion | Label votes are counted only when the vertex depth matches that frame's depth map (visibility test). |
| Incomplete coverage | Unobserved space stays empty rather than being made up. `observed_vertex_ratio` and the camera trajectory show coverage. Scene completion is **[next]**. |
| Unknown scale | Units are relative by default. Entering the camera height above ground (for example 1.5 m) scales the map to metres using the fitted ground plane. |

## 6. Backend, storage, GPU and deployment

**Installer and runtimes (built).** `npm run tauri build` produces an NSIS setup (17 MB, per-user, no admin rights) and an MSI (26 MB). They contain the app, the engine sources and a bundled `uv`. The heavy Python runtimes are installed on first use from the dashboard's **Engine** page (or headless: `semantic-3d-studio.exe --install-engine`, `--install-splat`, `--check`) into `%LOCALAPPDATA%/ai.semantic3d.studio/runtime`:
- **engine-venv:** reuses an existing CUDA PyTorch from a system Python 3.10–3.12 if there is one. Otherwise uv downloads its own Python 3.11 and PyTorch (CUDA 12.8 when an NVIDIA GPU is present, CPU otherwise; `S3D_TORCH_INDEX` overrides this).
- **splat-venv:** a uv-managed Python 3.10, torch 2.4.1+cu124 and the prebuilt gsplat wheel.

uv uses the Windows certificate store, so installs also work behind TLS-inspecting VPNs or proxies. Developers keep using `engine/.venv` and `engine/.splat-venv`; debug builds find them automatically, release builds never look at source folders.

**Desktop (built).** The Tauri 2 shell runs a Rust backend. It provides a video library and a persistent job store (`%APPDATA%/ai.semantic3d.studio/{library,jobs}`, one JSON file per job, reloaded on start). A FIFO queue sends one job at a time to the GPU. The engine is a supervised child process: progress is parsed from stdout, stderr goes to `engine.log`, cancel kills the process, the process is killed when the window closes, and jobs interrupted by a shutdown are marked failed. Output files are served to the WebView through Tauri's asset protocol, scoped to the app data folder. Every path that comes from the UI is checked against path-traversal attacks.

**Server / multi-user (next).** The engine CLI stays the same. Proposed setup:

```
Browser (same TS/Three.js UI, Tauri calls swapped for fetch)
   │ HTTPS
Rust axum API ── Postgres (videos, jobs, metrics) ── S3/MinIO (videos, outputs; presigned URLs)
   │ Redis queue
GPU workers (container: CUDA + engine), 1 job per GPU, autoscaled on queue depth (k8s + NVIDIA device plugin)
```

Sizing: a 4 GB laptop GPU handles all presets including splat training (measured below; the splat peak was under 0.5 GB of VRAM for 385k splats at 640 px). For High at 1080p and above, use a 12–24 GB GPU. COLMAP matching is CPU-bound, so plan 8 or more cores per worker.

## 7. API

The desktop API is a set of Tauri commands (`src-tauri/src/lib.rs`) **[built]**. The REST column is the equivalent proposed for server mode.

| Command | Args | Returns | REST equivalent |
|---|---|---|---|
| `system_info` | – | engine and splat runtime status (versions of every dependency, GPU, VRAM, interpreter paths, uv) | `GET /system` |
| `install_runtime` | `kind` = `engine` \| `splat` | installs the runtime with uv; streams `runtime-progress` events | `POST /runtimes/{kind}` |
| `import_videos` | `paths[]` | `Video[]` (copied into the library, extension-validated) | `POST /videos` (multipart / presigned) |
| `list_videos` / `delete_video` | `id` | `Video[]` / – | `GET /videos`, `DELETE /videos/{id}` |
| `create_job` | `videoIds[]`, `settings{preset, remove_vehicles, camera_height?, seg_model?, splat, profile}`, `name?` | `Job` (queued) | `POST /jobs` |
| `list_jobs` | – | `Job[]` with status, stage, progress, metrics | `GET /jobs` |
| `cancel_job` / `delete_job` | `id` | – | `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}` |
| `read_log` | `id, lines?` | last N log lines | `GET /jobs/{id}/log` |
| `job_output` | `id` | output folder (served by the asset protocol) | `GET /jobs/{id}/files/{path}` |
| `export_output` | `id, rel, dest` | copies a file or folder (traversal-safe) | presigned download |
| `save_bytes` | `path, bytes` | writes a viewer screenshot | client-side download |
| event `job-update` | – | `Job` on every progress change | WebSocket / SSE `/jobs/stream` |

Engine protocol: `python -m s3d --video A.mp4 [B.mp4 …] --out DIR --preset fast|balanced|high [--profile research|permissive] [--remove-vehicles] [--camera-height 1.5] [--seg-model PATH]`, then optionally `python -m s3d.splat --out DIR --iters N` in the splat runtime. It prints one JSON object per line: `progress{stage, stage_progress, progress, message}`, `result{metrics}` or `error{message}`.

## 8. Evaluation metrics

| Aspect | Computed on every run **[built]** | Benchmark protocol **[next]** |
|---|---|---|
| Geometric accuracy | frames registered / ratio, mean SfM reprojection error (px), mean track length, depth↔SfM alignment median relative error | ATE / RPE (TUM RGB-D, ScanNet, KITTI) using `evo`; Chamfer distance and F-score at 5 cm vs. GT meshes (Replica, ScanNet++); depth AbsRel / δ<1.25 |
| Semantic accuracy | mean per-vertex label confidence, per-class area / points / mean confidence (segmenter A/B on ADE20K val: §8) | 2D mIoU on the ADE20K val set (training script); 3D vertex mIoU on ScanNet / ScanNet++ after class mapping |
| Visual realism | mesh: photometric PSNR of reconstructed colour re-projected into all keyframes; splats: **PSNR / SSIM / LPIPS on held-out frames** (every 8th frame never trained on; exposure taken from the neighbouring training frames, raw PSNR kept as `heldout_psnr_raw_db`); the mesh is ray-cast from the same held-out cameras and scored the same way (`metrics.splat.mesh_*`); `splat_eval.jpg` shows source / mesh / splats side by side | per-scene benchmarks against published 3DGS numbers |
| Runtime | per-stage seconds and total | frames-vs-time and memory curves per preset and GPU |
| Scalability | mesh triangles, point count, voxel size | jobs/hour per GPU and queue latency in server mode |

**Measured on this machine** (RTX 3050 Laptop 4 GB, Windows 11, phone videos):

| Video | Preset | Pose mode | Frames localised | Pose quality | Photometric PSNR | Total time |
|---|---|---|---|---|---|---|
| corridor (54 s, walking forward) | fast | SfM | 60 / 60 | 0.52 px reproj., 2.5 % depth-align err | 21.0 dB | 62 s |
| corridor | high (older uniform keyframes) | SfM | 161 / 161 | 0.61 px, 2.7 % | 20.8 dB | 9 min 3 s |
| classroom (33 s, turning on the spot) | fast | rotation | 64 / 66 | 0.14° rotation residual | 18.6 dB | 67 s |
| hostel room (38 s, walking + turning in a small room) | fast (before global SfM) | rotation | 11 / 81 | 0.16° | – | 49 s, mostly failed |

Re-run on 2026-12-01 after adding global SfM, the depth-aligned fallback trigger and RAM-sized fusion (`balanced` preset, one job at a time; "fused" = frames that went into the map):

| Video | Pose mode | Frames fused | Pose quality | Photometric PSNR | Fusion blocks (RAM) | Total time |
|---|---|---|---|---|---|---|
| corridor | SfM | 60 / 60 | 0.54 px, 2.8 % | 21.2 dB | 2,752 (0.2 GB) | 87 s |
| classroom | SfM | 66 / 66 | 0.70 px, 3.1 % | 20.0 dB | 2,687 | 76 s |
| hostel room | global SfM / rotation (varies by run) | 41–62 / 161 | – | 20.3 dB | 1,127 | 165 s; partial room |
| wa2 (60 s, 60 fps; crashed the laptop before the fix) | SfM, or rotation in another run | 113 / 125, or 125 / 125 | 0.68 px, 3.7 % | 22.4 dB, or 19.3 dB | 16,298 (1.3 GB; the old code allocated 8 GB up front) | 532 s |
| wa3 (turning on the spot) | rotation, after global SfM was tried | 60 / 60 | – | 20.9 dB | 239 | 140 s |

Gaussian splats on the corridor (`fast` map, 52 training / 8 held-out frames, RTX 3050 4 GB):

| Iterations | Splats | Held-out PSNR | SSIM | LPIPS | Train time | Peak VRAM |
|---|---|---|---|---|---|---|
| 3,000 | 232k | 23.6 dB | 0.875 | 0.203 | 1 min 54 s | 0.49 GB |
| 7,000 | 385k | 23.6 dB | 0.876 | 0.178 | 3 min 53 s | – |

Mesh vs. splats on the **same 8 held-out corridor frames** (`balanced` map, 7,000 iterations, 528k splats, 7 min 16 s). The mesh is ray-cast from each held-out camera; its holes count as errors. The mesh even has an advantage here, because it was fused from those frames while the splats never saw them:

| Representation | PSNR | SSIM | LPIPS (lower is better) |
|---|---|---|---|
| Vertex-coloured TSDF mesh | 16.3 dB | 0.664 | 0.442 |
| Gaussian splats | **23.9 dB** | **0.883** | **0.176** |

Semantic segmentation on the full ADE20K validation set (2,000 images), Mask2Former Swin-T:

| Model | Input | 150-class mIoU | Pixel acc. | 20-map-class mIoU | Map pixel acc. |
|---|---|---|---|---|---|
| Pretrained (engine default) | 384×384 | 46.21 | 81.89 | 72.96 | 87.39 |
| Pretrained | 512×512 | 46.39 | 82.28 | 73.70 | 87.75 |
| **Fine-tuned 600 steps** (eff. batch 8, 512 crops, 4,800 images, 30 min on the RTX 3050) | 512×512 | **46.71** | **82.31** | **73.90** | **87.82** |

The published single-scale number for this model is 47.7 mIoU (different resize protocol), so the evaluation code reproduces it closely. The fine-tune gain is small because the model was already trained on ADE20K; the run shows the training pipeline works end to end on the full dataset in 4 GB of VRAM. Domain data (your own labelled frames) is where fine-tuning pays off. Per-map-class IoU after fine-tuning: sky 94.6, floor 85.6, building 85.2, ceiling 84.5, road 83.1, vehicle 82.1, person 81.7, furniture 80.2, wall 77.7, vegetation 76.3 … street furniture 48.6 (weakest). Logs: `training/runs/`; checkpoint: `models/seg-ade-ft512`.

**Improvement round, 2026-12-02.**

Segmenters through the engine's own `Segmenter` (same 20-class fold, same fp16 path) on 300 ADE20K validation images spread over the set, RTX 3050 4 GB:

| Model | Profile / preset | 20-map-class mIoU | Map pixel acc. | s / image | Peak VRAM |
|---|---|---|---|---|---|
| Mask2Former Swin-T ADE | research / fast | 74.85 | 87.54 | 0.11 | 0.19 GB |
| Mask2Former Swin-S ADE | research / balanced (before) | 75.20 | 87.70 | 0.14 | 0.23 GB |
| **EoMT-L ADE** | research / balanced + high | **79.85** | **90.82** | 0.27–0.30 | 2.08 GB |
| Mask2Former Swin-T COCO | permissive (before) | 62.03 | 81.63 | 0.13 | 0.19 GB |
| **EoMT-S COCO** | permissive / fast | 64.05 | 83.55 | 0.04 | 0.16 GB |
| **EoMT-B COCO** | permissive / balanced + high | 65.39 | 84.44 | 0.07 | 0.30 GB |

Gaussian splats, same corridor `fast` map, 7,000 iterations, 52 training / 8 held-out frames:

| Trainer | Splats | Held-out PSNR, raw | Held-out PSNR, neighbour exposure | SSIM | LPIPS | Time |
|---|---|---|---|---|---|---|
| Default strategy (before) | 373k | 23.42 dB | – | 0.880 | 0.176 | 248 s |
| **MCMC, 1M cap** | 1.0M | **25.69 dB** | **27.32 dB** | 0.905* | 0.139* | 431 s |

\*Scored on the neighbour-exposure render. "Raw" is the old metric (no exposure correction on held-out frames); "neighbour exposure" applies the mean colour transform of the adjacent training frames, which were never fitted on the held-out frame. `splats.ply` grows from 61 MB to 164 MB. `--cap-max` lowers the budget.

**Improvement round 2, 2026-12-02: Depth Anything 3 fallback, TUM RGB-D benchmark.**

DA3-BASE (any-view, 504 px, bf16 autocast) on the RTX 3050 4 GB: weights 0.51 GB; peak VRAM 2.33 GB for 25 frames (3.2 s) and 3.26 GB for 50 frames (12.4 s), i.e. about 1.4 GB + 37 MB per frame. The engine sizes the subset from free VRAM (≈40 frames after the segmenter and depth model are freed).

Fallback A/B, `fast` preset, one job at a time. "Same frames" = the mesh ray-cast from each run's own cameras into the frames both runs fused, scored on hit pixels:

| Video | Without DA3 (before) | With DA3 | Same-frames PSNR / coverage |
|---|---|---|---|
| Class.mp4 (seated, ~115° turn and back) | rotation, 64/66 fused | DA3, 33/66 | rotation 17.43 dB / 0.60, DA3 16.99 dB / 0.62 → **rotation kept** for true turns (≥80 % explained) |
| hostel (walk + turn, small room) | SfM, 9/81 fused, 3k-vertex fragment | DA3, 39/81, 65k vertices, desk / bed / towel recognisable | only 2 shared frames |
| ROOM.mp4 (turns, then walks out) | (rotation-only gave a poor map in earlier runs) | DA3, 39/79, 203k vertices, floor found, 126 s | – |

Trajectory accuracy against TUM RGB-D motion capture (`tools/eval_trajectory.py`; ATE = camera-centre RMSE after Sim(3) alignment, rotation error after the best global rotation). Videos made from `rgb.txt` at 30 fps, fr1 distortion left to COLMAP's SIMPLE_RADIAL:

| Sequence | Pose mode | Cameras | ATE RMSE | ATE median | Rotation error (median / max) | GT path |
|---|---|---|---|---|---|---|
| fr1_desk (hand-held desk sweep) | SfM | 90 / 90 | **2.15 cm** | 1.74 cm | 0.77° / 2.0° | 9.27 m |
| fr1_360 (turn in place, hand-held) | **DA3** | 39 / 90 | **7.90 cm** | 6.15 cm | 2.46° / 14.4° | 5.56 m |
| fr1_360, DA3 hidden | global SfM (rotation solver placed too few) | 22 / 90 | 19.96 cm | 18.51 cm | 7.00° / 13.8° | 2.51 m |

**Installed release app, end to end:** a silent per-user install, then a fresh-machine runtime install (uv-managed Python 3.11.15 + PyTorch, 138 s), then the GPU runtime and splat add-on (66 s + 62 s with a warm uv cache). A corridor job then ran in the installed app in 190 s (map + splats: held-out PSNR 23.3 dB, SSIM 0.870), and a second job ran with the fine-tuned checkpoint in 90 s.

## 9. Dashboard

**[built]**
- **Library:** import through a file dialog or drag-and-drop, hover-preview cards, multi-select for multi-camera jobs.
- **New-job form:** name, preset, vehicles-as-moving toggle, camera height (metric scale), photoreal splats, commercial-friendly model profile, custom segmentation model.
- **Engine:** status of both runtimes with every dependency version, one-click install / reinstall, live installer output.
- **Jobs:** KPI tiles, live queue with progress bars, a seven-stage tracker (eight with splats) with per-stage times, quality metrics, held-out splat metrics and comparison image, live engine log, cancel / delete / show files. Jobs persist across sessions, and an in-app toast appears on completion or failure.
- **3D viewer:**
  - Layers: photoreal splats (shown by default when trained), mesh, point cloud, trajectory with camera frustums, 3D object boxes, grid; shaded or photo material. The semantic colour modes switch the splats to their class-coloured version.
  - Models & licences panel: which weights produced the map, with their licence and training-data terms.
  - Colour modes: photo, semantic, blend, confidence. Minimum-confidence filter, point size.
  - Per-class toggles with area share (click to toggle, double-click to solo). The ceiling is hidden by default for a dollhouse view.
  - Object list that focuses the camera on an object.
  - Keyframe strip: click a frame, or a camera in the scene, to look through that exact camera, with the source frame overlaid at adjustable opacity.
  - WASD/QE fly navigation.
  - Measure: click two surface points for their distance and height difference (metres when the map has a metric scale, marked ≈ for monocular metric depth). Works with splats shown, since they share the mesh's frame.
  - Export of PLY, OBJ, GLB (RGB and semantic), LAS (classified), annotations JSON, COLMAP model + images, floor plan PNG, and PNG screenshots.

**[next]**
- Class filtering of splats (currently mesh / points only)
- Area measurement and floor-plan room outlines (vector)
- Side-by-side comparison of two jobs
- Annotation correction: relabel a region, which feeds back into fine-tuning

## 10. Output formats

| File | Content |
|---|---|
| `mesh.ply` / `mesh.obj` / `mesh.glb` | Textured (vertex-colour) triangle mesh, gravity-aligned with Y up and the ground at y = 0 |
| `mesh_semantic.ply` / `.glb` | Same mesh coloured with the class palette |
| `points.ply`, `points.las` | Fused point cloud. The LAS file is 1.4 point format 7, with `classification` = class id and an extra `confidence` byte |
| `mesh_labels.u8`, `mesh_conf.u8`, `points_*.u8` | Per-vertex class id and confidence (0–255), in PLY vertex order |
| `annotations.json` | Legend, per-class stats, 3D object instances (class, centre, size), cameras (K, world_from_camera, frame, time), metrics, file list |
| `colmap/sparse/0` + `frames/` | COLMAP text model in the same aligned frame, for gsplat / Nerfstudio (SfM mode) |
| `labels/` | Undistorted per-keyframe class maps (PNG, class ids) |
| `splats.ply` / `splats_semantic.ply` | Standard 3DGS PLY (SH degree 2): opens in SuperSplat, gsplat, Nerfstudio and web splat viewers. The semantic version has class colours as SH DC |
| `splat_labels.u8`, `splat_eval.jpg` | Per-splat class id; held-out frames vs. splat renders |
| `floorplan.png` | Top-down semantic plan (ceiling left out; each cell shows its highest point's class, so walls read as outlines), with scale bar and legend. `annotations.json` → `floorplan` gives `cell` size, `x0`/`z0` and `pad_px`: pixel (col, row) is world x = x0 + (col − pad + 0.5)·cell, z = z0 + (row − pad + 0.5)·cell |

**Verified with third-party software [built]** (`tools/`, corridor job):
- **Blender 4.2 LTS** (headless): imports `mesh.glb`, `mesh_semantic.glb`, `mesh.obj` and `mesh.ply` (138k vertices / 260k faces each, vertex colours present) and `points.ply` (161k points), and renders the GLBs from a source camera (`tools/verify_blender.py`). This check found and fixed a real bug: glTF colours must be linear, and Open3D wrote sRGB, so GLBs looked washed out.
- **MeshLab engine** (pymeshlab): loads all mesh, point and splat files; each mesh is 1 connected component with 0 non-manifold edges; the semantic versions contain exactly the 10 classes present (`tools/verify_meshlab.py`, which also writes a `.mlp` project).
- **LAS 1.4:** an independent struct-level parser of the ASPRS header and VLRs passes 9/9 spec checks: format 7, 37-byte records, extra-bytes VLR "confidence", bounds, counts, class range (`tools/verify_las.py`). Not yet done: a CloudCompare GUI check (installing CloudCompare system-wide was not permitted in the build session).

## 11. Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0 — MVP (done)** | Everything marked [built]: the seven-stage engine, Rust job system, dashboard, exports, metrics, segmentation fine-tuning, unit tests | Corridor video reconstructs 100 % of frames in about 1 minute (fast preset); exports verified in Blender, MeshLab and against the LAS spec |
| **1 — Accuracy** | **Done:** GLOMAP global SfM fallback; repeatable SfM; EoMT segmenters; rotation-mode focal search scored in pixels (it ran to the 2.0× limit on every phone video); Depth Anything 3 (DA3-BASE, Apache-2.0) pose + depth fallback for walk-and-turn videos; TUM RGB-D benchmark with a numpy ATE (fr1_desk, fr1_360). **Open:** bundle adjustment of DA3 poses on SIFT tracks and chunked DA3 passes; ALIKED+LightGlue via `colmap.exe` (the PyPI pycolmap wheel aborts on them); entropy-weighted label fusion; more TUM sequences (fr1_room, fr3_long_office_household) | Published numbers on TUM RGB-D, ScanNet++ and KITTI subsets |
| **2 — Realism (mostly done)** | **Done:** gsplat 3DGS stage, exposure compensation, splat viewer layer, semantic splats, held-out PSNR/SSIM/LPIPS, Windows installer with on-demand runtimes. mesh vs. splat comparison on the same held-out views. **Open:** depth-regularised splats | Corridor: 23.6 dB held-out PSNR (target > 25 dB for well-covered scenes) |
| **3 — Open vocabulary and instances** | SAM 2 tracks → 3D instances; CLIP features per voxel for text queries ("fire extinguisher") | Instance AP on ScanNet |
| **4 — Production** | axum server, Postgres, S3, Redis queue, GPU worker image, auth, quotas, code-signed installers, crash reporting, CI | Unattended multi-user operation; reproducible container builds |

## 12. Limitations of reconstruction from arbitrary video

- **Monocular scale is unknowable** without a reference. Maps are in relative units unless a camera height is entered (or, later, IMU/AR poses are supplied).
- **Insufficient overlap or parallax** breaks SfM. Pure rotation is handled by the rotation-only fallback, and footage that *mixes* walking and turning goes to Depth Anything 3 when SfM cannot scale its depth. DA3-BASE poses are less precise than SfM's (TUM fr1_360: 7.9 cm / 2.5° vs 2.2 cm / 0.8° for SfM on fr1_desk), maps from that path are softer, and only the ~40 keyframes that fit the GPU in one pass are fused. Very fast pans and cuts or edits in the video also produce partial registration. The job reports how many frames were localised and fused.
- **Run-to-run variation (fixed 2026-12-02):** multi-threaded COLMAP was not deterministic, so a difficult video could take the SfM path in one run and the rotation-only path in the next (wa2 test video: 113 frames fused by SfM at 22.4 dB in one run, 125 by rotation at 19.3 dB in another). SfM now seeds RANSAC, registers images in name order and matches and maps on one thread. The corridor video run twice gave identical maps (60/60 frames, 21.08 dB, 0.54 px, 667,020 triangles), at the cost of SfM taking about twice as long (65 s for 60 frames; whole job 124 s vs 87 s, which also includes EoMT). The global-mapper path has not yet been re-run twice.
- **Memory:** fusion sizes its voxel grid from the RAM that is free when it starts and coarsens the voxel when a scene would not fit (the progress message says so). On machines with little free RAM, large scenes therefore come out coarser rather than failing.
- **Motion blur, low light, rolling shutter and heavy compression** reduce feature matches and depth quality. Expect holes and noisy surfaces.
- **Textureless, reflective or transparent surfaces** (white walls, glass, mirrors, water) give unreliable depth and few features. They may be missing or distorted.
- **Scenes that are themselves dynamic** (crowds, traffic that fills the view, swaying vegetation) are partly removed by masking and the ≥2-views rule, but large movers can still corrupt poses.
- **Coverage:** only surfaces the camera saw are rebuilt. Backs of objects and occluded areas stay empty, and the far background is cut.
- **Semantics** are limited by ADE20K's label set and domain. Rare or specialised objects fall into `object`. Labels at object boundaries are less certain, and the confidence view shows this.
- **Drift on long trajectories:** loop closure is not enabled (it needs a vocabulary tree), so very long loops may not close exactly.
- **Licences:** see the next section.

### Licences of the models and data (checked 2026-11-30)

Every job records the models it used, with their licence and training data, in `annotations.json` → `models`, shown in the viewer's *Models & licences* panel.

| Component | Weights / code licence (source) | Training data | Profile |
|---|---|---|---|
| EoMT-L `ade20k_semantic_eomt_large_512` | Code MIT; HF weight card MIT (DINOv2 backbone Apache-2.0) | ADE20K: CSAIL says its released models are "for research only" | research (balanced, high) |
| Mask2Former `*-ade-semantic` | Code MIT; **weights CC BY-NC 4.0** ("All models available for download through this document are licensed under the Creative Commons Attribution-NonCommercial 4.0", Mask2Former MODEL_ZOO.md, checked 2026-12-02; the HF card only says `other`) | ADE20K, as above | research (fast) |
| EoMT-S/B `coco_panoptic_eomt_*_640_2x` | Code MIT; HF weight card MIT | COCO: annotations CC BY 4.0, images under their individual Flickr licences | permissive |
| Mask2Former `*-coco-panoptic` | Code MIT; **weights CC BY-NC 4.0** (same MODEL_ZOO.md statement) | COCO, as above | no longer used: it made the "permissive" profile non-commercial |
| Depth Anything V2 Small | Apache-2.0 (model card + upstream README) | DA-V2 training set | both |
| DA-V2 Metric Indoor Small | **Apache-2.0** on the authors' original checkpoint `depth-anything/Depth-Anything-V2-Metric-Hypersim-Small`; the `-hf` conversion used here has no tag | Hypersim, CC BY-SA 3.0 | both (rotation fallback) |
| DA-V2 Metric Outdoor Small | **Apache-2.0** on `depth-anything/Depth-Anything-V2-Metric-VKITTI-Small` | Virtual KITTI 2, **CC BY-NC-SA 3.0** | research only; the permissive profile uses the indoor model (range ~20 m) |
| Depth Anything 3 `DA3-BASE` | **Apache-2.0** code (official repo `ByteDance-Seed/Depth-Anything-3`, pinned to commit 3d835ec and installed `--no-deps`) and weights (HF card). Built from its config registry: its `api.py` imports the GPL-3.0 `evo` package, which is not installed | Not itemised on the model card; see the DA3 paper | both (walk-and-turn fallback) |
| COLMAP / pycolmap, Open3D, gsplat, Three.js, gaussian-splats-3d, uv | BSD / MIT / Apache-2.0 / MIT / MIT / MIT+Apache-2.0 | – | both |

The *permissive* profile (`--profile permissive` / "Commercial-friendly models only") avoids the ADE20K-trained weights and the Virtual-KITTI-trained depth. It is a risk reduction, not legal advice: whether weights inherit their training data's terms is unsettled, so have counsel review before shipping commercially.

## 13. Code structure

```
semantic-3d-studio/
├─ setup.bat / run_project.bat     developer setup / launch (Windows); end users use the installer
├─ engine/                         Python GPU engine (run by the Rust backend)
│  ├─ s3d/rotation.py              rotation-only fallback for turn-in-place videos
│  ├─ s3d/splat.py                 Gaussian-splat trainer (runs in the splat runtime)
│  ├─ s3d/__main__.py              CLI, stage orchestration, progress protocol, metrics
│  ├─ s3d/models.py                EoMT / Mask2Former, Depth Anything V2, Depth Anything 3 wrappers
│  ├─ s3d/geometry.py              keyframes, SfM, depth alignment, TSDF, voting, gravity, instances
│  ├─ s3d/export.py                PLY / OBJ / GLB / LAS / floor plan / side-cars
│  ├─ s3d/classes.py               20-class taxonomy + ADE20K mapping
│  ├─ tests/test_geometry.py       synthetic unit tests
│  ├─ requirements.txt / requirements.lock.txt / requirements-splat.txt
│  ├─ requirements-da3.txt         Depth Anything 3, pinned commit, installed with --no-deps
├─ training/finetune_segmentation.py   fine-tune + evaluate (150-class and 20-map-class mIoU)
├─ training/runs/                  ADE20K evaluation / fine-tuning logs
├─ tools/verify_blender.py, verify_meshlab.py, verify_las.py   export checks with third-party software
├─ tools/eval_trajectory.py      TUM RGB-D → MP4, and ATE / rotation error of a job vs. ground truth
├─ datasets/tum/                 TUM RGB-D fr1_desk, fr1_360 (CC BY 4.0; downloaded, not in the repo)
├─ frontend/                       Tauri 2 app
│  ├─ src-tauri/src/lib.rs         Rust backend (library, queue, two-step job runner, exports, CLI flags)
│  ├─ src-tauri/src/runtime.rs     runtime discovery + one-click install via bundled uv
│  ├─ src/main.ts                  dashboard (Library / Jobs / Viewer / Engine)
│  ├─ src/viewer.ts                Three.js viewer (mesh, points, splats, cameras)
│  └─ index.html, src/style.css
└─ docs/ARCHITECTURE.md            this document
```
