@echo off
rem One-time setup: Python engine venv (+CUDA PyTorch if missing) and the Tauri frontend.
setlocal EnableExtensions
cd /d "%~dp0"
set "VENV=%CD%\engine\.venv"
set "PY=%VENV%\Scripts\python.exe"

for %%c in (python node npm cargo) do (
  where %%c >nul 2>&1 || (echo [MISSING] %%c not found in PATH. Install Python 3.10-3.12, Node 20+, Rust ^(rustup^) and retry. & goto :fail)
)

if not exist "%PY%" (
  echo [SETUP] Creating engine virtual environment (reuses a system-wide PyTorch if present^)...
  python -m venv --system-site-packages "%VENV%" || goto :fail
)
rem pip >= 24.2 uses the Windows certificate store (needed behind VPN/proxy TLS inspection)
"%PY%" -m pip install -q --upgrade pip || python -m pip --python "%PY%" install -q --upgrade pip || goto :fail

"%PY%" -c "import torch" 2>nul || (
  echo [SETUP] Installing PyTorch with CUDA 12.8 ^(~3 GB^)...
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)
echo [SETUP] Installing engine requirements...
"%PY%" -m pip install -q -r engine\requirements.txt || goto :fail
"%PY%" -m pip install -q --no-deps -r engine\requirements-da3.txt || goto :fail
"%PY%" -m s3d.classes >nul && pushd engine && "%PY%" -m s3d --check && popd || goto :fail

echo [SETUP] Installing frontend packages...
pushd frontend && call npm install --no-fund --no-audit || (popd & goto :fail)
popd
echo.
echo Setup complete. Start the app with run_project.bat
echo (model weights ~300 MB download automatically on the first job)
pause
exit /b 0
:fail
echo.
echo Setup failed - see the message above.
pause
exit /b 1
