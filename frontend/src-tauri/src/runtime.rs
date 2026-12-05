//! Python runtimes for the AI engine and the Gaussian-splat add-on: discovery and one-click installation.
//!
//! Lookup order: env override -> developer venv next to the sources (debug builds only) -> per-user runtime in
//! %LOCALAPPDATA%/ai.semantic3d.studio/runtime (created by `install`) -> system Python (engine only).
//! Installation uses the bundled `uv`, which can download Python itself, so end users need no Python.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tauri::{AppHandle, Emitter, Manager};


fn dev_root() -> Option<PathBuf> {
    // shortcut: source-tree lookups only in debug builds, so an installed release never runs dev files
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine");
    (cfg!(debug_assertions) && dev.join("s3d").exists()).then_some(dev)
}

pub fn engine_dir(app: &AppHandle) -> PathBuf {
    if let Ok(p) = std::env::var("S3D_ENGINE_DIR") {
        return PathBuf::from(p);
    }
    dev_root().unwrap_or_else(|| app.path().resource_dir().map(|r| r.join("engine")).unwrap_or_default())
}

pub fn runtime_dir(app: &AppHandle) -> PathBuf {
    app.path().app_local_data_dir().unwrap_or_default().join("runtime")
}

fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) { venv.join("Scripts/python.exe") } else { venv.join("bin/python") }
}

/// Interpreter for the main engine.
pub fn engine_python(app: &AppHandle) -> PathBuf {
    if let Ok(p) = std::env::var("S3D_PYTHON") {
        return PathBuf::from(p);
    }
    let candidates = [dev_root().map(|d| d.join(".venv")), Some(runtime_dir(app).join("engine-venv"))];
    candidates
        .into_iter()
        .flatten()
        .map(|v| venv_python(&v))
        .find(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }))
}

/// Interpreter for Gaussian splatting (Python 3.10 + torch 2.4 + prebuilt gsplat), if installed.
pub fn splat_python(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("S3D_SPLAT_PYTHON") {
        return Some(PathBuf::from(p));
    }
    [dev_root().map(|d| d.join(".splat-venv")), Some(runtime_dir(app).join("splat-venv"))]
        .into_iter()
        .flatten()
        .map(|v| venv_python(&v))
        .find(|p| p.exists())
}

pub fn command(app: &AppHandle, python: &Path, module: &str) -> Command {
    let mut cmd = Command::new(python);
    cmd.current_dir(engine_dir(app))
        .args(["-m", module])
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONDONTWRITEBYTECODE", "1"); // the install dir may be read-only
    no_window(&mut cmd);
    cmd
}

pub fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let _ = cmd;
}

/// Run `python -m <module> --check` and return its JSON line.
pub fn check(app: &AppHandle, python: &Path, module: &str) -> Result<Value, String> {
    let out = command(app, python, module).args(["--check", "--out", "."]).output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    if let Some(v) = text.lines().find_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["type"] == "check") {
        return Ok(v);
    }
    let err = String::from_utf8_lossy(&out.stderr);
    Err(err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("check failed").to_string())
}

pub fn status(app: &AppHandle) -> Value {
    let engine_py = engine_python(app);
    let splat_py = splat_python(app);
    let engine = check(app, &engine_py, "s3d");
    let splat = splat_py.as_ref().map(|p| check(app, p, "s3d.splat"));
    json!({
        "engine_dir": engine_dir(app), "runtime_dir": runtime_dir(app), "uv": uv(app),
        "python": engine_py, "ready": engine.is_ok(),
        "check": engine.as_ref().ok(), "error": engine.as_ref().err(),
        "splat_python": splat_py, "splat_ready": matches!(splat, Some(Ok(_))),
        "splat_check": splat.as_ref().and_then(|r| r.as_ref().ok()),
        "splat_error": splat.as_ref().and_then(|r| r.as_ref().err()),
    })
}

fn uv(app: &AppHandle) -> Option<PathBuf> {
    let exe = if cfg!(windows) { "uv.exe" } else { "uv" };
    let bundled = [
        app.path().resource_dir().ok().map(|r| r.join("bin").join(exe)),
        Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bin").join(exe)),
    ];
    bundled.into_iter().flatten().find(|p| p.exists()).or_else(|| {
        Command::new("uv").arg("--version").output().ok().filter(|o| o.status.success()).map(|_| PathBuf::from("uv"))
    })
}

fn has_nvidia_gpu() -> bool {
    let mut cmd = Command::new("nvidia-smi");
    no_window(&mut cmd);
    cmd.arg("-L").output().map(|o| o.status.success()).unwrap_or(false)
}

/// A system Python 3.10-3.12 that already has CUDA PyTorch can be reused (saves a ~3 GB download).
fn system_python_with_cuda_torch() -> Option<String> {
    if std::env::var("S3D_FRESH_RUNTIME").is_ok() {
        return None;
    }
    let probe = "import sys, torch; print(sys.executable if (3,10) <= sys.version_info[:2] <= (3,12) and torch.cuda.is_available() else '')";
    ["python", "py", "python3"].iter().find_map(|py| {
        let mut cmd = Command::new(py);
        no_window(&mut cmd);
        let out = cmd.args(["-c", probe]).output().ok()?;
        let exe = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (out.status.success() && !exe.is_empty()).then_some(exe)
    })
}

/// Install `kind` ("engine" or "splat"). `report(line)` receives human-readable progress.
pub fn install(app: &AppHandle, kind: &str, report: &dyn Fn(&str)) -> Result<(), String> {
    let uv = uv(app).ok_or("uv not found (it ships with the installer; developers: `pip install uv`)")?;
    let engine = engine_dir(app);
    let rt = runtime_dir(app);
    fs::create_dir_all(&rt).map_err(|e| e.to_string())?;
    let mut log = fs::File::create(rt.join(format!("install-{kind}.log"))).map_err(|e| e.to_string())?;
    // uv writes console-script launchers (.exe) to TEMP; antivirus scanners sometimes lock fresh executables
    // there ("Access is denied"), so give uv its own temp dir and retry each step.
    let tmp = rt.join("tmp");
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let mut step = |title: &str, args: &[&str]| -> Result<(), String> {
        report(title);
        let mut last = String::new();
        for attempt in 1..=3 {
            if attempt > 1 {
                report(&format!("  retrying ({attempt}/3) after: {last}"));
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
            let _ = writeln!(log, "\n== {title} (attempt {attempt})\n$ uv {}", args.join(" "));
            let mut cmd = Command::new(&uv);
            no_window(&mut cmd);
            let mut child = cmd
                .args(args)
                .env("UV_NATIVE_TLS", "1") // use the OS certificate store (corporate proxies / VPNs)
                .env("UV_PYTHON_INSTALL_DIR", rt.join("python"))
                .env("TEMP", &tmp)
                .env("TMP", &tmp)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("cannot run uv: {e}"))?;
            let stderr = child.stderr.take().unwrap();
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let _ = writeln!(log, "{line}");
                if line.trim_start().starts_with("error") {
                    last = line.trim().to_string();
                }
                if !line.trim().is_empty() {
                    report(&format!("  {}", line.trim()));
                }
            }
            let status = child.wait().map_err(|e| e.to_string())?;
            if status.success() {
                return Ok(());
            }
            if last.is_empty() {
                last = status.to_string();
            }
        }
        Err(format!("{title} failed: {last}; see {}", rt.join(format!("install-{kind}.log")).display()))
    };

    match kind {
        "engine" => {
            let venv = rt.join("engine-venv");
            let py = venv_python(&venv);
            let venv_s = venv.to_string_lossy().to_string();
            let py_s = py.to_string_lossy().to_string();
            if let Some(sys_py) = system_python_with_cuda_torch() {
                step("Creating engine environment (reusing your CUDA PyTorch)",
                     &["venv", "--clear", "--system-site-packages", "--python", &sys_py, &venv_s])?;
            } else {
                // S3D_FRESH_RUNTIME also forces a uv-managed Python download (simulates a machine without Python)
                let managed = if std::env::var("S3D_FRESH_RUNTIME").is_ok() { "--managed-python" } else { "--python-preference=managed" };
                step("Creating engine environment (Python 3.11)", &["venv", "--clear", managed, "--python", "3.11", &venv_s])?;
                // S3D_TORCH_INDEX overrides the wheel index (e.g. .../whl/cu126 for older drivers, .../whl/cpu)
                let index = std::env::var("S3D_TORCH_INDEX").unwrap_or_else(|_| {
                    if has_nvidia_gpu() { "https://download.pytorch.org/whl/cu128" } else { "https://download.pytorch.org/whl/cpu" }.into()
                });
                step(if index.contains("/cpu") { "Installing PyTorch (CPU)" } else { "Installing PyTorch with CUDA (~3 GB)" }, &["pip", "install", "--python", &py_s, "torch", "torchvision", "--index-url", &index])?;
            }
            let req = engine.join("requirements.txt").to_string_lossy().to_string();
            step("Installing engine packages", &["pip", "install", "--python", &py_s, "-r", &req])?;
            // --no-deps: DA3's pyproject pins numpy<2 and xformers, which it does not need (see the file's header)
            let da3 = engine.join("requirements-da3.txt").to_string_lossy().to_string();
            step("Installing Depth Anything 3 (pose fallback)", &["pip", "install", "--python", &py_s, "--no-deps", "-r", &da3])?;
            report("Checking the engine");
            let v = check(app, &py, "s3d")?;
            report(&format!("Engine ready: {v}"));
        }
        "splat" => {
            if !has_nvidia_gpu() {
                return Err("Gaussian splatting needs an NVIDIA GPU".into());
            }
            let venv = rt.join("splat-venv");
            let py = venv_python(&venv);
            let venv_s = venv.to_string_lossy().to_string();
            let py_s = py.to_string_lossy().to_string();
            step("Creating splat environment (Python 3.10)", &["venv", "--clear", "--python-preference=managed", "--python", "3.10", &venv_s])?;
            step("Installing PyTorch 2.4 + CUDA 12.4 (~2.5 GB)",
                 &["pip", "install", "--python", &py_s, "torch==2.4.1", "torchvision==0.19.1",
                   "--index-url", "https://download.pytorch.org/whl/cu124"])?;
            let req = engine.join("requirements-splat.txt").to_string_lossy().to_string();
            step("Installing gsplat (prebuilt CUDA kernels) + tools", &["pip", "install", "--python", &py_s, "-r", &req])?;
            report("Checking gsplat");
            let v = check(app, &py, "s3d.splat")?;
            report(&format!("Splat add-on ready: {v}"));
        }
        _ => return Err(format!("unknown runtime {kind}")),
    }
    Ok(())
}

/// Tauri command wrapper: streams progress as `runtime-progress` events.
#[tauri::command]
pub async fn install_runtime(app: AppHandle, kind: String) -> Result<(), String> {
    let a = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let report = |m: &str| {
            let _ = a.emit("runtime-progress", json!({ "kind": kind, "message": m }));
        };
        let r = install(&a, &kind, &report);
        let _ = a.emit("runtime-progress", json!({ "kind": kind, "done": true, "error": r.as_ref().err() }));
        r
    })
    .await
    .map_err(|e| e.to_string())?
}
