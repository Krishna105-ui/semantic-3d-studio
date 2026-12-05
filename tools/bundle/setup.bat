@echo off
rem One-time setup of this folder's Python runtime (no admin rights, no system Python needed).
rem   setup.bat         semantic mapping engine
rem   setup.bat splat   + photoreal Gaussian-splat add-on (NVIDIA GPU)
rem Paths are kept outside ( ) blocks because this folder may sit under a path containing parentheses.
setlocal EnableExtensions
cd /d "%~dp0"
set "UV=bin\uv.exe"
rem The runtime lives under a short per-user path: Windows loads DLLs only from paths under 260 characters
rem (pycolmap's are long), and a venv cannot be moved to another folder or PC anyway.
set "RT=%LOCALAPPDATA%\Semantic3D-Model"
set "UV_NATIVE_TLS=1"
set "UV_PYTHON_INSTALL_DIR=%RT%\python"
if not exist "%RT%\tmp" mkdir "%RT%\tmp"
rem uv's launchers in the default TEMP can be locked by antivirus ("Access is denied")
set "TEMP=%RT%\tmp"
set "TMP=%RT%\tmp"
set "PYTHONPATH=%CD%\engine"
if /i "%~1"=="splat" goto splat

set "PY=%RT%\engine\Scripts\python.exe"
if exist "%PY%" goto deps
rem Reuse a system Python that already has CUDA PyTorch (saves a ~3 GB download)
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 || goto fresh
for /f "delims=" %%p in ('python -c "import sys;print(sys.executable)"') do set "SYSPY=%%p"
echo [setup] Reusing the CUDA PyTorch of %SYSPY%
"%UV%" venv --system-site-packages --python "%SYSPY%" "%RT%\engine" || goto fail
goto deps
:fresh
echo [setup] Downloading Python 3.11 and PyTorch (about 3 GB)...
"%UV%" venv --python-preference=managed --python 3.11 "%RT%\engine" || goto fail
set "IDX=cpu"
nvidia-smi >nul 2>&1 && set "IDX=cu128"
rem same override as the app (e.g. S3D_TORCH_INDEX=cu126 for older drivers, cpu to force CPU)
if defined S3D_TORCH_INDEX set "IDX=%S3D_TORCH_INDEX%"
"%UV%" pip install --python "%PY%" torch torchvision --index-url https://download.pytorch.org/whl/%IDX% || goto fail
:deps
echo [setup] Installing engine libraries...
"%UV%" pip install --python "%PY%" -r engine\requirements.txt || goto fail
rem --no-deps: DA3 pins numpy<2 and xformers, which it does not need
"%UV%" pip install --python "%PY%" --no-deps -r engine\requirements-da3.txt || goto fail
"%PY%" -m s3d --check --out "%RT%\tmp" || goto fail
echo.
echo [setup] Ready (runtime in %RT%). Run:  run.bat path\to\video.mp4
echo         Optional photoreal add-on:  setup.bat splat
exit /b 0

:splat
nvidia-smi >nul 2>&1 || goto nogpu
set "SPY=%RT%\splat\Scripts\python.exe"
if exist "%SPY%" goto splatdeps
echo [setup] Downloading Python 3.10 and PyTorch 2.4.1 CUDA 12.4 for gsplat (about 2.5 GB)...
"%UV%" venv --python-preference=managed --python 3.10 "%RT%\splat" || goto fail
"%UV%" pip install --python "%SPY%" torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124 || goto fail
:splatdeps
"%UV%" pip install --python "%SPY%" -r engine\requirements-splat.txt || goto fail
"%SPY%" -m s3d.splat --check --out "%RT%\tmp" || goto fail
echo.
echo [setup] Photoreal add-on ready; run.bat now also trains Gaussian splats.
exit /b 0

:nogpu
echo [setup] The photoreal add-on needs an NVIDIA GPU (nvidia-smi not found).
:fail
echo.
echo [setup] FAILED - see the message above.
exit /b 1
