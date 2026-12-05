@echo off
rem Starts Semantic 3D Studio (Rust/Tauri app). The Rust backend launches the Python engine per job.
setlocal
cd /d "%~dp0"
if not exist "engine\.venv\Scripts\python.exe" call setup.bat || exit /b 1
if not exist "frontend\node_modules" call setup.bat || exit /b 1
cd frontend
call npm run tauri dev
