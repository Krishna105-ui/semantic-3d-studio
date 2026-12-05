Semantic 3D Model - portable, runnable folder
=============================================

Video (indoor or outdoor) -> camera poses, depth, textured mesh, semantic labels, optional photoreal Gaussian splats.
Everything the pipeline needs is in this folder; after setup it runs offline. Windows x64.

1. setup.bat          one-time: installs the Python runtime into %LOCALAPPDATA%\Semantic3D-Model
                      (reuses a CUDA PyTorch already on the PC, else downloads Python + PyTorch)
   setup.bat splat    optional: photoreal Gaussian-splat add-on (NVIDIA GPU, about 2.5 GB)
2. run.bat <video> [options]
     --preset fast|balanced|high     speed vs detail (default balanced)
     --camera-height 1.5             camera height in metres -> map in metres
     --profile permissive            commercial-friendly weights only (COCO-panoptic labels)
     --seg-model weights\seg-ade-ft512   the ADE20K fine-tuned segmentation model
     --remove-vehicles               treat vehicles as moving objects
   Results go to output\<video name>\

Outputs
  mesh.glb / mesh.obj / mesh.ply        textured (photo-colour) mesh
  mesh_semantic.glb / .ply              mesh coloured by class
  points.ply, points.las                point cloud (LAS 1.4 with classification + confidence)
  splats.ply, splats_semantic.ply       3D Gaussian splats (with the add-on; open in any 3DGS viewer)
  annotations.json                      classes, objects, cameras, quality metrics, model licences
  colmap\                               camera poses (COLMAP format)

weights\  (the models; each folder loads with transformers' from_pretrained)
  facebook--mask2former-swin-{tiny,small,base-IN21k}-ade-semantic   semantics, presets fast/balanced/high
  facebook--mask2former-swin-{tiny,small,base}-coco-panoptic        semantics, --profile permissive
  depth-anything--Depth-Anything-V2-Small-hf                        depth (scale from camera motion)
  depth-anything--Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf metric depth (turn-on-the-spot videos)
  seg-ade-ft512                                                     Swin-Tiny fine-tuned on ADE20K at 512 px

engine\   pipeline code (python -m s3d --help, python -m s3d.splat --help)
bin\uv.exe  Python/package installer used by setup.bat

Licences: ADE20K-trained weights are research-only (CSAIL); the metric-outdoor depth model was trained on
non-commercial data (Virtual KITTI 2). Use --profile permissive for commercial work. Each map's annotations.json
lists the exact models used and their licences.
