//! Rust backend: video library, persistent job queue, GPU engine supervisor and exports.
//! The Python engine (`python -m s3d`) runs as a child process and streams JSON lines on stdout.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, State};

mod runtime;

const VIDEO_EXT: &[&str] = &["mp4", "mov", "m4v", "avi", "mkv", "webm", "mpg", "mpeg", "3gp", "wmv"];

#[derive(Serialize, Deserialize, Clone)]
pub struct Video {
    id: String,
    name: String,
    file: String,
    size: u64,
    added_at: u64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Settings {
    preset: String,
    remove_vehicles: bool,
    camera_height: Option<f64>,
    seg_model: Option<String>,
    #[serde(default)]
    splat: bool,
    #[serde(default)]
    profile: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Job {
    id: String,
    name: String,
    video_ids: Vec<String>,
    settings: Settings,
    status: String, // queued | running | completed | failed | cancelled
    stage: String,
    stage_progress: f64,
    progress: f64,
    message: String,
    error: Option<String>,
    metrics: Option<Value>,
    created_at: u64,
    started_at: Option<u64>,
    finished_at: Option<u64>,
}

#[derive(Default)]
struct Queue {
    pending: VecDeque<String>,
    child: Option<(String, Arc<Mutex<Child>>)>,
}

pub struct AppState {
    root: PathBuf,
    queue: Mutex<Queue>,
    wake: Condvar,
    jobs: Mutex<Vec<Job>>,
}

type Res<T> = Result<T, String>;

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn new_id() -> String {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{:x}", n)
}

fn err<E: ToString>(e: E) -> String {
    e.to_string()
}

/// Reject ids/relative paths that could escape our data folder (trust boundary: values come from the UI).
fn safe_rel(rel: &str) -> Res<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(format!("invalid path: {rel}"));
    }
    Ok(p.to_path_buf())
}

impl AppState {
    fn videos_dir(&self) -> PathBuf {
        self.root.join("library")
    }
    fn job_dir(&self, id: &str) -> Res<PathBuf> {
        Ok(self.root.join("jobs").join(safe_rel(id)?))
    }
    fn save(&self, job: &Job) {
        if let Ok(dir) = self.job_dir(&job.id) {
            let _ = fs::create_dir_all(&dir);
            let _ = fs::write(dir.join("job.json"), serde_json::to_vec_pretty(job).unwrap_or_default());
        }
    }
    fn update(&self, app: &AppHandle, id: &str, f: impl FnOnce(&mut Job)) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
            f(job);
            self.save(job);
            let _ = app.emit("job-update", job.clone());
        }
    }
}

// ------------------------------------------------------------------ worker

fn worker(app: AppHandle) {
    let state = app.state::<AppState>();
    loop {
        let id = {
            let mut q = state.queue.lock().unwrap();
            while q.pending.is_empty() {
                q = state.wake.wait(q).unwrap();
            }
            q.pending.pop_front().unwrap()
        };
        let job = match state.jobs.lock().unwrap().iter().find(|j| j.id == id && j.status == "queued") {
            Some(j) => j.clone(),
            None => continue, // cancelled or deleted while queued
        };
        let result = run_job(&app, &state, &job);
        state.queue.lock().unwrap().child = None;
        state.update(&app, &id, |j| {
            j.finished_at = Some(now());
            if j.status == "cancelled" {
                return;
            }
            match result {
                Ok(()) if j.metrics.is_some() => {
                    j.status = "completed".into();
                    j.progress = 1.0;
                    j.stage = "done".into();
                }
                Ok(()) => {
                    j.status = "failed".into();
                    j.error.get_or_insert("Engine exited without a result (see log)".into());
                }
                Err(e) => {
                    j.status = "failed".into();
                    j.error.get_or_insert(e);
                }
            }
        });
    }
}

const SPLAT_SHARE: f64 = 0.3; // share of the progress bar used by splat training when enabled

fn run_job(app: &AppHandle, state: &AppState, job: &Job) -> Res<()> {
    let dir = state.job_dir(&job.id)?;
    let out = dir.join("output");
    fs::create_dir_all(&out).map_err(err)?;
    let videos: Vec<PathBuf> = {
        let lib = state.videos_dir();
        job.video_ids
            .iter()
            .map(|v| read_video(&lib, v).map(|meta| lib.join(&meta.id).join(&meta.file)))
            .collect::<Res<_>>()?
    };
    let s = &job.settings;
    let mut cmd = runtime::command(app, &runtime::engine_python(app), "s3d");
    cmd.arg("--video").args(&videos).arg("--out").arg(&out).args(["--preset", &s.preset]);
    cmd.args(["--profile", if s.profile.as_deref() == Some("permissive") { "permissive" } else { "research" }]);
    if s.remove_vehicles {
        cmd.arg("--remove-vehicles");
    }
    if let Some(h) = s.camera_height.filter(|h| *h > 0.0) {
        cmd.args(["--camera-height", &h.to_string()]);
    }
    if let Some(m) = s.seg_model.as_ref().filter(|m| !m.trim().is_empty()) {
        cmd.args(["--seg-model", m.trim()]);
    }
    state.update(app, &job.id, |j| {
        j.status = "running".into();
        j.started_at = Some(now());
        j.message = "Starting engine".into();
    });
    let engine_share = if s.splat { 1.0 - SPLAT_SHARE } else { 1.0 };
    let log = fs::File::create(dir.join("engine.log")).map_err(err)?;
    let result = run_process(app, state, &job.id, cmd, log, |p| p * engine_share)
        .map_err(|e| format!("{e}. If the engine is not installed, open the Engine page."))?;
    let Some(result) = result else { return Ok(()) };
    state.update(app, &job.id, |j| {
        j.metrics = result.get("metrics").cloned();
        j.message = "Map ready".into();
    });
    if !s.splat || is_cancelled(state, &job.id) {
        return Ok(());
    }

    // optional photoreal step: never fails the job, the semantic map is already complete
    let Some(py) = runtime::splat_python(app) else {
        state.update(app, &job.id, |j| j.message = "Map ready · splats skipped: install the photoreal add-on on the Engine page".into());
        return Ok(());
    };
    let iters = match s.preset.as_str() { "fast" => "3000", "high" => "15000", _ => "7000" };
    let mut cmd = runtime::command(app, &py, "s3d.splat");
    cmd.arg("--out").arg(&out).args(["--iters", iters]);
    let log = fs::OpenOptions::new().append(true).open(dir.join("engine.log")).map_err(err)?;
    match run_process(app, state, &job.id, cmd, log, |p| engine_share + p * SPLAT_SHARE) {
        Ok(Some(r)) => state.update(app, &job.id, |j| {
            if let (Some(m), Some(sp)) = (j.metrics.as_mut(), r.get("splat")) {
                m["splat"] = sp.clone();
            }
            j.message = "Map + photoreal splats ready".into();
        }),
        Ok(None) => {}
        Err(e) => state.update(app, &job.id, |j| {
            let why = j.error.take().unwrap_or(e);
            j.message = format!("Map ready · splats failed: {why}");
        }),
    }
    Ok(())
}

fn is_cancelled(state: &AppState, id: &str) -> bool {
    state.jobs.lock().unwrap().iter().any(|j| j.id == id && j.status == "cancelled")
}

/// Run one engine process: stream JSON progress into the job, return its `result` message (None if cancelled).
fn run_process(app: &AppHandle, state: &AppState, id: &str, mut cmd: Command, log: fs::File, scale: impl Fn(f64) -> f64) -> Res<Option<Value>> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log))
        .spawn()
        .map_err(|e| format!("Could not start Python ({e})"))?;
    let stdout = child.stdout.take().unwrap();
    let child = Arc::new(Mutex::new(child));
    state.queue.lock().unwrap().child = Some((id.to_string(), child.clone()));
    let mut result = None;
    for line in BufReader::new(stdout).lines().map_while(Result::ok) {
        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
        let s = |k: &str| msg.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
        let f = |k: &str| msg.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        match msg.get("type").and_then(Value::as_str) {
            Some("progress") => state.update(app, id, |j| {
                j.stage = s("stage");
                j.stage_progress = f("stage_progress");
                j.progress = scale(f("progress"));
                let m = s("message");
                if !m.is_empty() {
                    j.message = m;
                }
            }),
            Some("result") => result = Some(msg),
            Some("error") => state.update(app, id, |j| j.error = Some(s("message"))),
            _ => {}
        }
    }
    let status = child.lock().unwrap().wait().map_err(err)?;
    if is_cancelled(state, id) {
        return Ok(None);
    }
    if !status.success() {
        let e = state.jobs.lock().unwrap().iter().find(|j| j.id == id).and_then(|j| j.error.clone());
        return Err(e.unwrap_or_else(|| format!("Engine exited with {status}")));
    }
    Ok(result)
}

fn read_video(lib: &Path, id: &str) -> Res<Video> {
    let raw = fs::read(lib.join(safe_rel(id)?).join("video.json")).map_err(|_| format!("video {id} not found"))?;
    serde_json::from_slice(&raw).map_err(err)
}

// ------------------------------------------------------------------ commands

#[tauri::command]
fn data_dir(state: State<AppState>) -> String {
    state.root.to_string_lossy().into()
}

#[tauri::command]
async fn system_info(app: AppHandle) -> Res<Value> {
    tauri::async_runtime::spawn_blocking(move || runtime::status(&app)).await.map_err(err)
}

#[tauri::command]
async fn import_videos(state: State<'_, AppState>, paths: Vec<String>) -> Res<Vec<Video>> {
    let lib = state.videos_dir();
    let mut added = vec![];
    for p in paths {
        let src = PathBuf::from(&p);
        let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if !VIDEO_EXT.contains(&ext.as_str()) {
            return Err(format!("{} is not a supported video ({})", src.display(), VIDEO_EXT.join(", ")));
        }
        let name = src.file_name().and_then(|n| n.to_str()).unwrap_or("video").to_string();
        let id = new_id();
        let dir = lib.join(&id);
        fs::create_dir_all(&dir).map_err(err)?;
        let file = format!("source.{ext}");
        let dst = dir.join(&file);
        let size = tauri::async_runtime::spawn_blocking(move || fs::copy(&src, &dst)).await.map_err(err)?.map_err(err)?;
        let v = Video { id, name, file, size, added_at: now() };
        fs::write(dir.join("video.json"), serde_json::to_vec_pretty(&v).unwrap()).map_err(err)?;
        added.push(v);
    }
    Ok(added)
}

#[tauri::command]
fn list_videos(state: State<AppState>) -> Vec<Video> {
    let lib = state.videos_dir();
    let mut out: Vec<Video> = fs::read_dir(&lib)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| read_video(&lib, e.file_name().to_str()?).ok())
        .collect();
    out.sort_by_key(|v| std::cmp::Reverse(v.added_at));
    out
}

#[tauri::command]
fn delete_video(state: State<AppState>, id: String) -> Res<()> {
    let used = state.jobs.lock().unwrap().iter().any(|j| j.video_ids.contains(&id) && matches!(j.status.as_str(), "queued" | "running"));
    if used {
        return Err("Video is used by an active job".into());
    }
    fs::remove_dir_all(state.videos_dir().join(safe_rel(&id)?)).map_err(err)
}

#[tauri::command]
fn create_job(app: AppHandle, state: State<AppState>, video_ids: Vec<String>, settings: Settings, name: Option<String>) -> Res<Job> {
    if video_ids.is_empty() {
        return Err("Select at least one video".into());
    }
    if !["fast", "balanced", "high"].contains(&settings.preset.as_str()) {
        return Err("Unknown preset".into());
    }
    let lib = state.videos_dir();
    let first = read_video(&lib, &video_ids[0])?;
    for v in &video_ids[1..] {
        read_video(&lib, v)?;
    }
    let job = Job {
        id: new_id(),
        name: name.filter(|n| !n.trim().is_empty()).unwrap_or(first.name),
        video_ids,
        settings,
        status: "queued".into(),
        stage: "queued".into(),
        stage_progress: 0.0,
        progress: 0.0,
        message: "Waiting for GPU".into(),
        error: None,
        metrics: None,
        created_at: now(),
        started_at: None,
        finished_at: None,
    };
    state.save(&job);
    state.jobs.lock().unwrap().insert(0, job.clone());
    state.queue.lock().unwrap().pending.push_back(job.id.clone());
    state.wake.notify_one();
    let _ = app.emit("job-update", job.clone());
    Ok(job)
}

#[tauri::command]
fn list_jobs(state: State<AppState>) -> Vec<Job> {
    state.jobs.lock().unwrap().clone()
}

#[tauri::command]
fn cancel_job(app: AppHandle, state: State<AppState>, id: String) -> Res<()> {
    let child = {
        let mut q = state.queue.lock().unwrap();
        q.pending.retain(|j| j != &id);
        q.child.as_ref().filter(|(cid, _)| cid == &id).map(|(_, c)| c.clone())
    };
    state.update(&app, &id, |j| {
        if matches!(j.status.as_str(), "queued" | "running") {
            j.status = "cancelled".into();
            j.message = "Cancelled".into();
            j.finished_at = Some(now());
        }
    });
    if let Some(c) = child {
        c.lock().unwrap().kill().map_err(err)?;
    }
    Ok(())
}

#[tauri::command]
fn delete_job(state: State<AppState>, id: String) -> Res<()> {
    let mut jobs = state.jobs.lock().unwrap();
    if jobs.iter().any(|j| j.id == id && matches!(j.status.as_str(), "queued" | "running")) {
        return Err("Cancel the job before deleting it".into());
    }
    jobs.retain(|j| j.id != id);
    let dir = state.job_dir(&id)?;
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(err)?;
    }
    Ok(())
}

#[tauri::command]
fn job_output(state: State<AppState>, id: String) -> Res<String> {
    Ok(state.job_dir(&id)?.join("output").to_string_lossy().into())
}

#[tauri::command]
fn read_log(state: State<AppState>, id: String, lines: Option<usize>) -> Res<String> {
    let text = fs::read_to_string(state.job_dir(&id)?.join("engine.log")).unwrap_or_default();
    let all: Vec<&str> = text.lines().collect();
    Ok(all[all.len().saturating_sub(lines.unwrap_or(300))..].join("\n"))
}

/// Copy an output file (or the COLMAP folder) to a user-chosen destination.
#[tauri::command]
async fn export_output(state: State<'_, AppState>, id: String, rel: String, dest: String) -> Res<()> {
    let src = state.job_dir(&id)?.join("output").join(safe_rel(&rel)?);
    let dest = PathBuf::from(dest);
    tauri::async_runtime::spawn_blocking(move || copy_any(&src, &dest)).await.map_err(err)?
}

fn copy_any(src: &Path, dest: &Path) -> Res<()> {
    if src.is_dir() {
        fs::create_dir_all(dest).map_err(err)?;
        for e in fs::read_dir(src).map_err(err)?.flatten() {
            copy_any(&e.path(), &dest.join(e.file_name()))?;
        }
        Ok(())
    } else {
        fs::copy(src, dest).map(|_| ()).map_err(|e| format!("{}: {e}", src.display()))
    }
}

#[tauri::command]
fn save_bytes(path: String, bytes: Vec<u8>) -> Res<()> {
    fs::write(path, bytes).map_err(err)
}

fn load_jobs(state: &AppState) {
    let mut jobs: Vec<Job> = fs::read_dir(state.root.join("jobs"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| serde_json::from_slice(&fs::read(e.path().join("job.json")).ok()?).ok())
        .collect();
    jobs.sort_by_key(|j: &Job| std::cmp::Reverse(j.created_at));
    let mut q = state.queue.lock().unwrap();
    for j in jobs.iter_mut() {
        if j.status == "running" {
            j.status = "failed".into();
            j.error = Some("Interrupted: the app was closed while this job was running".into());
            state.save(j);
        } else if j.status == "queued" {
            q.pending.push_front(j.id.clone()); // oldest first after reverse sort
        }
    }
    *state.jobs.lock().unwrap() = jobs;
}

/// Runs a maintenance command without UI; output goes to stdout and runtime/cli.log. Returns the exit code.
fn cli(app: &AppHandle, flag: &str) -> i32 {
    let log_path = runtime::runtime_dir(app).join("cli.log");
    let _ = fs::create_dir_all(log_path.parent().unwrap());
    let log = Mutex::new(fs::File::create(&log_path).ok());
    let say = |m: &str| {
        println!("{m}");
        if let Some(f) = log.lock().unwrap().as_mut() {
            use std::io::Write;
            let _ = writeln!(f, "{m}");
        }
    };
    let r = match flag {
        "--install-engine" => runtime::install(app, "engine", &say),
        "--install-splat" => runtime::install(app, "splat", &say),
        _ => {
            say(&serde_json::to_string_pretty(&runtime::status(app)).unwrap_or_default());
            Ok(())
        }
    };
    match r {
        Ok(()) => { say("OK"); 0 }
        Err(e) => { say(&format!("ERROR: {e}")); 1 }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let root = app.path().app_data_dir()?;
            fs::create_dir_all(root.join("jobs"))?;
            fs::create_dir_all(root.join("library"))?;
            let state = AppState { root, queue: Mutex::default(), wake: Condvar::new(), jobs: Mutex::default() };
            load_jobs(&state);
            app.manage(state);
            let handle = app.handle().clone();
            // headless maintenance mode (scripted / IT installs): --install-engine, --install-splat, --check
            let args: Vec<String> = std::env::args().skip(1).collect();
            if let Some(flag) = args.iter().find(|a| matches!(a.as_str(), "--install-engine" | "--install-splat" | "--check")) {
                let flag = flag.clone();
                std::thread::spawn(move || std::process::exit(cli(&handle, &flag)));
                return Ok(());
            }
            if let Some(w) = app.get_webview_window("main") {
                w.show()?;
            }
            std::thread::spawn(move || worker(handle));
            app.state::<AppState>().wake.notify_one();
            Ok(())
        })
        .on_window_event(|window, event| {
            // never leave an orphaned GPU process behind
            if let tauri::WindowEvent::Destroyed = event {
                if let Some((_, c)) = window.state::<AppState>().queue.lock().unwrap().child.take() {
                    let _ = c.lock().unwrap().kill();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            data_dir, system_info, runtime::install_runtime, import_videos, list_videos, delete_video, create_job, list_jobs,
            cancel_job, delete_job, job_output, read_log, export_output, save_bytes
        ])
        .run(tauri::generate_context!())
        .expect("tauri runtime error");
}

#[cfg(test)]
mod tests {
    use super::safe_rel;

    #[test]
    fn rejects_path_escape() {
        assert!(safe_rel("mesh.ply").is_ok());
        assert!(safe_rel("colmap/sparse/0").is_ok());
        for bad in ["", "../x", "a/../../b", "/etc/passwd", "C:\\Windows", "..\\x"] {
            assert!(safe_rel(bad).is_err(), "{bad}");
        }
    }
}
