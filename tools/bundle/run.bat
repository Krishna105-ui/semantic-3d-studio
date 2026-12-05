@echo off
rem Video -> semantic 3D map (+ photoreal splats when "setup.bat splat" was run). Runs offline from .\weights.
rem   run.bat <video> [engine options]
rem   e.g.  run.bat walk.mp4 --preset high --camera-height 1.5
rem         run.bat walk.mp4 --seg-model weights\seg-ade-ft512      (the ADE20K fine-tuned model)
setlocal EnableExtensions
if "%~1"=="" goto usage
if not exist "%~f1" goto missing
set "VIDEO=%~f1"
set "NAME=%~n1"
cd /d "%~dp0"
set "RT=%LOCALAPPDATA%\Semantic3D-Model"
set "PY=%RT%\engine\Scripts\python.exe"
if not exist "%PY%" call setup.bat || exit /b 1
set "S3D_WEIGHTS=%CD%\weights"
set "HF_HUB_OFFLINE=1"
set "PYTHONPATH=%CD%\engine"
set "PYTHONIOENCODING=utf-8"
set "OUT=%CD%\output\%NAME%"
shift
set ARGS=
:args
if "%~1"=="" goto go
set ARGS=%ARGS% %1
shift
goto args
:go
echo [run] %VIDEO% -^> %OUT%
"%PY%" -m s3d --video "%VIDEO%" --out "%OUT%" %ARGS% || goto fail
if not exist "%RT%\splat\Scripts\python.exe" goto done
echo [run] Training photoreal Gaussian splats...
"%RT%\splat\Scripts\python.exe" -m s3d.splat --out "%OUT%" --iters 7000 || echo [run] Splats failed; the semantic map is still complete.
:done
echo.
echo [run] Done. Map: %OUT%
echo       mesh.glb / mesh_semantic.glb open in Blender or Windows 3D Viewer; points.las in CloudCompare.
exit /b 0

:usage
echo Usage: run.bat ^<video^> [--preset fast^|balanced^|high] [--camera-height M] [--profile permissive] [--seg-model DIR]
exit /b 1
:missing
echo [run] Video not found: %~1
exit /b 1
:fail
echo [run] FAILED - see the messages above.
exit /b 1
