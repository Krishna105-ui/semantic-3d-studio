import './style.css';
import { invoke, convertFileSrc } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { open, save } from '@tauri-apps/plugin-dialog';
import { revealItemInDir } from '@tauri-apps/plugin-opener';
import { Viewer, type Annotations, type ColorMode } from './viewer';

interface Video { id: string; name: string; file: string; size: number; added_at: number }
interface Job {
  id: string; name: string; video_ids: string[]; status: string; stage: string; stage_progress: number; progress: number;
  message: string; error?: string; metrics?: Record<string, any>; created_at: number; started_at?: number; finished_at?: number;
  settings: { preset: string; remove_vehicles: boolean; camera_height?: number; seg_model?: string; splat?: boolean; profile?: string };
}

const STAGES: [string, string][] = [
  ['frames', 'Keyframes'], ['semantics', 'Segmentation'], ['sfm', 'Camera poses'], ['depth', 'Depth'],
  ['fusion', 'TSDF fusion'], ['labeling', '3D labelling'], ['export', 'Export'],
];
const stagesOf = (j: Job) => j.settings.splat ? [...STAGES, ['splat', 'Photoreal splats'] as [string, string]] : STAGES;
const EXPORTS: [string, string, string][] = [
  ['mesh.ply', 'Mesh · PLY', 'ply'], ['mesh_semantic.ply', 'Semantic mesh · PLY', 'ply'], ['mesh.obj', 'Mesh · OBJ', 'obj'],
  ['mesh.glb', 'Mesh · GLB', 'glb'], ['mesh_semantic.glb', 'Semantic · GLB', 'glb'], ['points.ply', 'Points · PLY', 'ply'],
  ['points.las', 'Points · LAS (classified)', 'las'], ['annotations.json', 'Annotations · JSON', 'json'],
  ['splats.ply', 'Splats · 3DGS PLY', 'ply'], ['splats_semantic.ply', 'Semantic splats · PLY', 'ply'],
  ['floorplan.png', 'Floor plan · PNG', 'png'],
];

const $ = <T extends HTMLElement = HTMLElement>(s: string) => document.querySelector<T>(s)!;
const esc = (s: unknown) => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const fmtSize = (b: number) => b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(1)} MB`;
const fmtDate = (s: number) => new Date(s * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
const fmtDur = (s: number) => s >= 3600 ? `${Math.floor(s / 3600)}h ${Math.floor(s / 60) % 60}m` : s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${Math.round(s)}s`;

let videos: Video[] = [], jobs: Job[] = [];
const selected = new Set<string>();
let preset = 'balanced', currentJob: string | null = null, viewerJob: string | null = null;
let viewer: Viewer | null = null, ann: Annotations | null = null, outDir = '', hudText = '';

function toast(msg: string, bad = false) {
  const d = document.createElement('div');
  d.textContent = msg; if (bad) d.className = 'bad';
  $('#toast').append(d); setTimeout(() => d.remove(), bad ? 8000 : 3500);
}
async function call<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  try { return await invoke<T>(cmd, args); } catch (e) { toast(String(e), true); throw e; }
}

// ---------------------------------------------------------------- navigation
function show(view: string) {
  document.querySelectorAll('.nav button').forEach(b => b.classList.toggle('active', (b as HTMLElement).dataset.view === view));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === `view-${view}`));
  if (view === 'viewer') { viewer ??= makeViewer(); viewer.resize(); renderJobPick(); }
}
document.querySelectorAll<HTMLElement>('.nav button').forEach(b => b.onclick = () => show(b.dataset.view!));

// ---------------------------------------------------------------- engine status
let sysInfo: any = null, installing = '';
async function checkEngine() {
  $('#sys small') && ($('#sys small').textContent = 'checking…');
  const info = sysInfo = await invoke<any>('system_info').catch(e => ({ ready: false, error: String(e) }));
  const c = info.check;
  $('#sys').innerHTML = `<span class="dot ${info.ready ? 'ok' : 'bad'}"></span><div><b>Engine ${info.ready ? 'ready' : 'not installed'}</b><small>${
    info.ready ? esc(c.cuda ? `${c.gpu} · ${c.vram_gb} GB` : 'CPU only (slow)') : 'click to install'}</small></div>`;
  $('#sys').title = info.ready ? `Python ${c.python} · torch ${c.torch}\n${info.engine_dir}` : String(info.error ?? '');
  const splat = $<HTMLInputElement>('#splat');
  splat.disabled = !info.splat_ready;
  $('#splatOpt').title = info.splat_ready ? '' : 'Install the photoreal add-on on the Engine page first';
  if (!info.splat_ready) splat.checked = false;
  renderEngine();
}
$('#sys').onclick = () => show('engine');
$('#recheck').onclick = () => checkEngine();

function renderEngine() {
  const i = sysInfo ?? {};
  const card = (kind: string, title: string, ready: boolean, rows: [string, unknown][], err: unknown, note: string) => `
    <div class="row1"><h2>${title}</h2><span class="pill ${ready ? 'completed' : 'failed'}">${ready ? 'ready' : 'not installed'}</span></div>
    <p class="muted">${note}</p>
    <div class="metrics">${rows.filter(([, v]) => v != null).map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join('')}</div>
    ${!ready && err ? `<div class="error">${esc(err)}</div>` : ''}
    <div class="actions"><button class="${ready ? '' : 'primary'}" data-install="${kind}" ${installing || (kind === 'splat' && i.check && !i.check.cuda) ? 'disabled' : ''}>
      ${installing === kind ? 'Installing…' : ready ? 'Reinstall' : 'Install'}</button></div>`;
  const c = i.check ?? {}, s = i.splat_check ?? {};
  $('#rt-engine').innerHTML = card('engine', 'Semantic mapping engine', !!i.ready,
    [['GPU', c.gpu ?? (i.ready ? 'none (CPU)' : null)], ['VRAM', c.vram_gb ? `${c.vram_gb} GB` : null], ['PyTorch', c.torch], ['Transformers', c.transformers], ['Open3D', c.open3d], ['pycolmap', c.pycolmap], ['Python', c.python], ['Interpreter', i.python]],
    i.error, 'EoMT / Mask2Former, Depth Anything V2, COLMAP, Open3D. Reuses a CUDA PyTorch already on this PC, otherwise downloads Python 3.11 + PyTorch (~3–4 GB).');
  $('#rt-splat').innerHTML = card('splat', 'Photoreal add-on (Gaussian splatting)', !!i.splat_ready,
    [['gsplat', s.gsplat], ['PyTorch', s.torch], ['CUDA', s.cuda == null ? null : s.cuda ? 'yes' : 'no'], ['Interpreter', i.splat_python]],
    i.splat_error ?? (i.splat_python ? null : 'Not installed'), 'Trains 3D Gaussian splats for photorealistic views. Needs an NVIDIA GPU; downloads Python 3.10 + PyTorch 2.4 + prebuilt gsplat (~2.5 GB).');
  document.querySelectorAll<HTMLButtonElement>('[data-install]').forEach(b => b.onclick = () => installRuntime(b.dataset.install!));
}

async function installRuntime(kind: string) {
  installing = kind; renderEngine();
  $('#rtlog').textContent = `Installing ${kind}…\n`;
  try { await invoke('install_runtime', { kind }); toast(`${kind === 'engine' ? 'Engine' : 'Photoreal add-on'} installed`); }
  catch (e) { toast(String(e), true); }
  installing = ''; checkEngine();
}
listen<{ kind: string; message?: string; done?: boolean; error?: string }>('runtime-progress', e => {
  const log = $('#rtlog');
  if (e.payload.message) log.textContent += e.payload.message + '\n';
  if (e.payload.done) log.textContent += e.payload.error ? `FAILED: ${e.payload.error}\n` : 'Done.\n';
  log.scrollTop = log.scrollHeight;
});

// ---------------------------------------------------------------- library
async function loadVideos() { videos = await call<Video[]>('list_videos'); renderVideos(); }
function renderVideos() {
  for (const id of [...selected]) if (!videos.some(v => v.id === id)) selected.delete(id);
  $('#videos').innerHTML = videos.length ? videos.map(v => `
    <div class="vcard ${selected.has(v.id) ? 'sel' : ''}" data-id="${v.id}">
      <video src="${videoUrl(v)}#t=1" preload="metadata" muted></video><span class="tick">${selected.has(v.id) ? '✓' : ''}</span>
      <button class="del" data-del="${v.id}" title="Delete video" aria-label="Delete ${esc(v.name)}">✕</button>
      <div class="meta"><b title="${esc(v.name)}">${esc(v.name)}</b><small>${fmtSize(v.size)} · ${fmtDate(v.added_at)}</small></div>
    </div>`).join('') : '<div class="empty">No videos yet. Import a walkthrough of a room, building, street or garden.</div>';
  document.querySelectorAll<HTMLElement>('.vcard').forEach(c => {
    c.onclick = () => { selected.has(c.dataset.id!) ? selected.delete(c.dataset.id!) : selected.add(c.dataset.id!); renderVideos(); };
    const vid = c.querySelector('video')!;
    c.onmouseenter = () => vid.play().catch(() => {}); c.onmouseleave = () => vid.pause();
  });
  document.querySelectorAll<HTMLElement>('[data-del]').forEach(b => b.onclick = async e => {
    e.stopPropagation();
    if (!confirm('Delete this video from the library?')) return;
    await call('delete_video', { id: b.dataset.del }); loadVideos();
  });
  const n = selected.size;
  $('#selInfo').textContent = n === 0 ? 'Select one or more videos.' : n === 1 ? '1 video → single-camera reconstruction.' : `${n} videos → multi-camera reconstruction of one scene.`;
  $<HTMLButtonElement>('#startBtn').disabled = n === 0;
}
let dataRoot = '';
const sep = () => dataRoot.includes('\\') ? '\\' : '/';
const videoUrl = (v: Video) => convertFileSrc([dataRoot, 'library', v.id, v.file].join(sep()));

async function importPaths(paths: string[]) {
  if (!paths.length) return;
  toast(`Importing ${paths.length} video(s)…`);
  const added = await call<Video[]>('import_videos', { paths });
  added.forEach(v => selected.add(v.id));
  await loadVideos();
}
$('#importBtn').onclick = async () => {
  const p = await open({ multiple: true, filters: [{ name: 'Video', extensions: ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'webm', 'mpg', 'mpeg', '3gp', 'wmv'] }] });
  if (p) importPaths(Array.isArray(p) ? p : [p]);
};
getCurrentWebview().onDragDropEvent(e => {
  const drop = $('#drop');
  if (e.payload.type === 'over' || e.payload.type === 'enter') drop.classList.add('over');
  else drop.classList.remove('over');
  if (e.payload.type === 'drop') { show('library'); importPaths(e.payload.paths); }
});
$('#preset').querySelectorAll<HTMLElement>('button').forEach(b => b.onclick = () => {
  preset = b.dataset.v!; $('#preset').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
});
$('#newJob').onsubmit = async e => {
  e.preventDefault();
  const h = parseFloat($<HTMLInputElement>('#camH').value);
  const job = await call<Job>('create_job', {
    videoIds: [...selected], name: $<HTMLInputElement>('#jobName').value || null,
    settings: { preset, remove_vehicles: $<HTMLInputElement>('#rmVeh').checked, camera_height: h > 0 ? h : null, seg_model: $<HTMLInputElement>('#segModel').value || null,
      splat: $<HTMLInputElement>('#splat').checked, profile: $<HTMLInputElement>('#permissive').checked ? 'permissive' : 'research' },
  });
  $<HTMLInputElement>('#jobName').value = '';
  currentJob = job.id; toast('Job queued'); show('jobs');
};

// ---------------------------------------------------------------- jobs
async function loadJobs() { jobs = await call<Job[]>('list_jobs'); renderJobs(); }
function elapsed(j: Job) { return j.started_at ? ((j.finished_at ?? Date.now() / 1000) - j.started_at) : 0; }
function renderJobs() {
  const running = jobs.filter(j => j.status === 'running' || j.status === 'queued').length;
  const badge = $('#runningBadge'); badge.hidden = !running; badge.textContent = String(running);
  const done = jobs.filter(j => j.status === 'completed');
  const avg = done.length ? done.reduce((a, j) => a + elapsed(j), 0) / done.length : 0;
  $('#kpis').innerHTML = [
    [videos.length, 'Videos in library'], [done.length, 'Maps built'], [running, 'Queued / running'], [avg ? fmtDur(avg) : '–', 'Avg. processing time'],
  ].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
  $('#jobs').innerHTML = jobs.length ? jobs.map(j => `
    <div class="job ${j.id === currentJob ? 'sel' : ''}" data-id="${j.id}">
      <div class="row1"><b>${esc(j.name)}</b><span class="pill ${j.status}">${j.status}</span></div>
      <div class="bar"><i style="width:${(j.progress * 100).toFixed(1)}%"></i></div>
      <small>${esc(j.status === 'failed' ? j.error ?? j.message : j.message)} · ${j.settings.preset} · ${j.video_ids.length} video(s) · ${fmtDate(j.created_at)}</small>
    </div>`).join('') : '<div class="empty">No jobs yet. Pick videos in the Library and start processing.</div>';
  document.querySelectorAll<HTMLElement>('.job').forEach(c => c.onclick = () => { currentJob = c.dataset.id!; renderJobs(); });
  renderDetail();
}
const METRIC_LABELS: Record<string, string> = {
  pose_mode: 'Pose mode', frames_registered: 'Frames localised', registration_ratio: 'Registration ratio',
  sfm_reprojection_error_px: 'Reprojection error (px)', rotation_residual_deg: 'Rotation residual (°)',
  depth_alignment_rel_error: 'Depth align. error', photometric_psnr_db: 'Photometric PSNR (dB)', mean_label_confidence: 'Mean label conf.',
  observed_vertex_ratio: 'Observed vertices', mesh_triangles: 'Triangles', points: 'Points', sfm_points: 'Sparse points', units: 'Units', device: 'Device',
  profile: 'Model profile', heldout_psnr_db: 'PSNR (dB)', heldout_ssim: 'SSIM', heldout_lpips: 'LPIPS (lower = better)', splats: 'Splats', iterations: 'Iterations', seconds: 'Training time (s)',
};
const metricsHtml = (m: Record<string, any>) => Object.entries(METRIC_LABELS).filter(([k]) => k in m)
  .map(([k, l]) => `<div><span>${l}</span><b>${esc(typeof m[k] === 'number' && !Number.isInteger(m[k]) ? (k.includes('ratio') || k.includes('conf') || k.includes('align') ? `${(m[k] * 100).toFixed(1)}%` : m[k]) : m[k]?.toLocaleString?.() ?? m[k])}</b></div>`).join('');

let logTimer = 0;
async function renderDetail() {
  const j = jobs.find(x => x.id === currentJob);
  clearInterval(logTimer);
  if (!j) { $('#jobDetail').innerHTML = '<p class="muted">Select a job to see stages, metrics and logs.</p>'; return; }
  const stages = stagesOf(j);
  const si = stages.findIndex(s => s[0] === j.stage);
  const t = j.metrics?.timings_s ?? {};
  $('#jobDetail').innerHTML = `
    <div class="row1" style="display:flex;justify-content:space-between;gap:10px"><h2>${esc(j.name)}</h2><span class="pill ${j.status}">${j.status}</span></div>
    <small class="muted">${j.video_ids.length} video(s) · preset ${j.settings.preset}${j.settings.camera_height ? ` · camera ${j.settings.camera_height} m` : ''}${j.started_at ? ` · ${fmtDur(elapsed(j))}` : ''}</small>
    ${j.error ? `<div class="error">${esc(j.error)}</div>` : ''}
    <div class="stages">${stages.map(([k, l], i) => {
      const done = j.status === 'completed' || i < si, now = i === si && j.status === 'running';
      const p = done ? 1 : now ? j.stage_progress : 0;
      return `<div class="stg ${done ? 'done' : now ? 'now' : ''}"><span class="ic">${done ? '✓' : i + 1}</span><span>${l}</span><div class="bar"><i style="width:${p * 100}%"></i></div><span>${(t[k] ?? (k === 'splat' ? j.metrics?.splat?.seconds : 0)) ? fmtDur(t[k] ?? j.metrics!.splat.seconds) : now ? `${Math.round(p * 100)}%` : ''}</span></div>`;
    }).join('')}</div>
    ${j.status === 'running' ? `<p class="muted">${esc(j.message)}</p>` : ''}
    <div class="actions">
      ${j.status === 'completed' ? '<button class="primary" id="openJob">Open in 3D viewer</button>' : ''}
      ${['queued', 'running'].includes(j.status) ? '<button id="cancelJob" class="danger">Cancel</button>' : '<button id="delJob" class="danger">Delete</button>'}
      <button id="revealJob">Show files</button>
    </div>
    ${j.metrics ? `<h3>Quality metrics</h3><div class="metrics">${metricsHtml(j.metrics)}</div>` : ''}
    ${j.metrics?.splat ? `<h3 style="margin-top:16px">Photoreal splats · held-out frames</h3><div class="metrics">${metricsHtml(j.metrics.splat)}</div><p class="muted tiny">Left: real frame never used for training · right: splat render from the same camera</p><img class="evalimg" id="splatEval" alt="Held-out frames vs splat renders" />` : ''}
    <h3 style="margin-top:16px">Engine log</h3><pre class="log" id="log">…</pre>`;
  $('#openJob') && ($('#openJob').onclick = () => openInViewer(j.id));
  $('#cancelJob') && ($('#cancelJob').onclick = () => call('cancel_job', { id: j.id }));
  $('#delJob') && ($('#delJob').onclick = async () => {
    if (!confirm('Delete this job and all of its outputs?')) return;
    await call('delete_job', { id: j.id }); currentJob = null; loadJobs();
  });
  $('#revealJob').onclick = async () => revealItemInDir(await call<string>('job_output', { id: j.id }));
  if (j.metrics?.splat) call<string>('job_output', { id: j.id }).then(d => {
    const img = document.getElementById('splatEval') as HTMLImageElement | null;
    if (img) img.src = convertFileSrc([d, 'splat_eval.jpg'].join(sep())) + `?v=${j.finished_at ?? 0}`;
  });
  const refresh = async () => {
    const el = document.getElementById('log'); if (!el) return;
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - 20;
    el.textContent = (await invoke<string>('read_log', { id: j.id, lines: 400 }).catch(() => '')) || '(empty)';
    if (atBottom) el.scrollTop = el.scrollHeight;
  };
  refresh();
  if (j.status === 'running') logTimer = setInterval(refresh, 2000);
}

let renderPending = false;
listen<Job>('job-update', e => {
  const i = jobs.findIndex(j => j.id === e.payload.id);
  const prev = jobs[i]?.status;
  if (i >= 0) jobs[i] = e.payload; else jobs.unshift(e.payload);
  if (prev !== e.payload.status && e.payload.status === 'completed') toast(`“${e.payload.name}” is ready`);
  if (prev !== e.payload.status && e.payload.status === 'failed') toast(`“${e.payload.name}” failed: ${e.payload.error ?? ''}`, true);
  if (!renderPending) { renderPending = true; requestAnimationFrame(() => { renderPending = false; renderJobsLight(); }); }
});
/** Progress events arrive often: update bars in place, re-render fully only on status changes. */
function renderJobsLight() {
  const sel = jobs.find(j => j.id === currentJob);
  const statusShown = document.querySelector(`.job[data-id="${currentJob}"] .pill`)?.textContent;
  if (!sel || statusShown !== sel.status || !document.querySelector('.stages')) return renderJobs();
  for (const j of jobs) {
    const card = document.querySelector(`.job[data-id="${j.id}"]`);
    if (!card) return renderJobs();
    (card.querySelector('.bar i') as HTMLElement).style.width = `${j.progress * 100}%`;
    card.querySelector('small')!.textContent = `${j.message} · ${j.settings.preset} · ${j.video_ids.length} video(s) · ${fmtDate(j.created_at)}`;
  }
  const si = stagesOf(sel).findIndex(s => s[0] === sel.stage);
  document.querySelectorAll('.stg').forEach((el, i) => {
    el.className = `stg ${i < si ? 'done' : i === si ? 'now' : ''}`;
    el.querySelector('.ic')!.textContent = i < si ? '✓' : String(i + 1);
    (el.querySelector('.bar i') as HTMLElement).style.width = `${(i < si ? 1 : i === si ? sel.stage_progress : 0) * 100}%`;
    el.querySelector('span:last-child')!.textContent = i === si ? `${Math.round(sel.stage_progress * 100)}%` : '';
  });
  const msg = document.querySelector('#jobDetail > p.muted'); if (msg) msg.textContent = sel.message;
}

// ---------------------------------------------------------------- viewer
function makeViewer() {
  const v = new Viewer($('#canvasHost'));
  v.onCameraPick = i => lookThrough(i);
  v.onMeasure = text => { $('#hud').textContent = `Measure: ${text}`; };
  return v;
}
$<HTMLInputElement>('#measure').onchange = e => {
  const on = (e.target as HTMLInputElement).checked;
  if (viewer) { viewer.measuring = on; viewer.clearMeasure(); }
  $('#hud').textContent = on ? 'Measure: click two points on the surface' : hudText;
}
function renderJobPick() {
  const done = jobs.filter(j => j.status === 'completed');
  $('#jobPick').innerHTML = done.length ? done.map(j => `<option value="${j.id}" ${j.id === viewerJob ? 'selected' : ''}>${esc(j.name)} · ${fmtDate(j.created_at)}</option>`).join('')
    : '<option>No completed jobs yet</option>';
  if (!viewerJob && done[0]) openInViewer(done[0].id);
}
$<HTMLSelectElement>('#jobPick').onchange = e => openInViewer((e.target as HTMLSelectElement).value);

const fileUrl = (rel: string) => convertFileSrc([outDir, ...rel.split('/')].join(sep()));
async function openInViewer(id: string) {
  viewerJob = id; show('viewer');
  outDir = await call<string>('job_output', { id });
  $('#hud').textContent = 'Loading map…';
  try {
    ann = await (await fetch(fileUrl('annotations.json'))).json() as Annotations;
    await viewer!.load(fileUrl, ann);
  } catch (e) { $('#hud').textContent = 'Could not load this map'; toast(String(e), true); return; }
  const m = ann.metrics;
  hudText = `${m.mesh_triangles.toLocaleString()} triangles · ${m.points.toLocaleString()} points · ${ann.cameras.length} cameras · units: ${m.units}`;
  $('#hud').textContent = hudText;
  $<HTMLInputElement>('#measure').checked = viewer!.measuring = false;
  // splats are the photoreal layer: show them instead of the mesh when the job trained them
  const sp = document.querySelector<HTMLInputElement>('[data-l=splats]')!, me = document.querySelector<HTMLInputElement>('[data-l=mesh]')!;
  sp.disabled = !viewer!.hasSplats; sp.checked = viewer!.hasSplats; me.checked = !viewer!.hasSplats;
  sp.parentElement!.title = viewer!.hasSplats ? 'Photorealistic 3D Gaussian splats' : 'Not trained for this job (tick “Photoreal Gaussian splats” when creating it)';
  syncControls(); renderClasses(); renderObjects(); renderStrip(); renderExports(); renderModels();
  $('#quality').innerHTML = metricsHtml(m);
}
function syncControls() {
  document.querySelectorAll<HTMLInputElement>('#layers input').forEach(i => viewer!.setLayer(i.dataset.l!, i.checked));
  viewer!.mode = document.querySelector<HTMLElement>('#colorMode .on')!.dataset.v as ColorMode;
  viewer!.minConf = +$<HTMLInputElement>('#minConf').value;
  viewer!.setPointSize(+$<HTMLInputElement>('#ptSize').value);
  viewer!.recolor();
}
document.querySelectorAll<HTMLInputElement>('#layers input').forEach(i => i.onchange = () => viewer?.setLayer(i.dataset.l!, i.checked));
$('#colorMode').querySelectorAll<HTMLElement>('button').forEach(b => b.onclick = () => {
  $('#colorMode').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
  if (viewer) { viewer.mode = b.dataset.v as ColorMode; viewer.recolor(); }
});
$<HTMLInputElement>('#minConf').oninput = e => {
  const v = +(e.target as HTMLInputElement).value; $('#confVal').textContent = `${Math.round(v * 100)}%`;
  if (viewer) { viewer.minConf = v; viewer.filter(); }
};
$<HTMLInputElement>('#ptSize').oninput = e => viewer?.setPointSize(+(e.target as HTMLInputElement).value);

function renderClasses() {
  const stats = ann!.class_stats, total = stats.reduce((a, c) => a + c.area, 0) || 1;
  $('#classes').innerHTML = stats.filter(c => c.area > 0 || c.points > 0).sort((a, b) => b.area - a.area).map(c => {
    const col = ann!.legend[c.id].color;
    return `<div class="cls ${viewer!.visible.has(c.id) ? '' : 'off'}" data-id="${c.id}" title="Mean confidence ${(c.mean_conf * 100).toFixed(0)}% · click: toggle · double-click: solo">
      <input type="checkbox" ${viewer!.visible.has(c.id) ? 'checked' : ''} tabindex="-1" /><i style="background:rgb(${col})"></i><span>${esc(c.name)}</span><small>${(c.area / total * 100).toFixed(1)}%</small></div>`;
  }).join('');
  document.querySelectorAll<HTMLElement>('.cls').forEach(el => {
    const id = +el.dataset.id!;
    el.onclick = () => { viewer!.visible.has(id) ? viewer!.visible.delete(id) : viewer!.visible.add(id); viewer!.filter(); renderClasses(); };
    el.ondblclick = () => { viewer!.visible = new Set([id]); viewer!.filter(); renderClasses(); };
  });
}
$('#allCls').onclick = () => { if (!viewer || !ann) return; viewer.visible = new Set(ann.legend.map(c => c.id)); viewer.filter(); renderClasses(); };

function renderObjects() {
  const objs = ann!.objects;
  $('#objects').innerHTML = objs.length ? objs.map(o => `<div data-id="${o.id}"><span><i style="display:inline-block;width:9px;height:9px;border-radius:3px;background:rgb(${ann!.legend[o.class_id].color})"></i> ${esc(o.class)} #${o.id}</span><small>${o.size.map(s => s.toFixed(2)).join(' × ')}</small></div>`).join('')
    : '<small class="muted">No separable objects found.</small>';
  document.querySelectorAll<HTMLElement>('#objects [data-id]').forEach(el => el.onclick = () => {
    const o = objs[+el.dataset.id!]; exitCam(); viewer!.focus(o.center, o.size);
    viewer!.setLayer('boxes', true); document.querySelector<HTMLInputElement>('[data-l=boxes]')!.checked = true;
  });
}

function renderStrip() {
  $('#strip').innerHTML = ann!.cameras.map((c, i) => `<img src="${fileUrl(c.frame)}" data-i="${i}" title="Frame at ${c.time.toFixed(1)} s (camera ${c.cam})" loading="lazy" />`).join('');
  document.querySelectorAll<HTMLElement>('#strip img').forEach(el => el.onclick = () => lookThrough(+el.dataset.i!));
}
function lookThrough(i: number) {
  const c = ann!.cameras[i];
  viewer!.viewFrom(i);
  const ov = $<HTMLImageElement>('#overlay');
  ov.src = fileUrl(c.frame); ov.style.display = 'block'; ov.style.opacity = $<HTMLInputElement>('#overlayOp').value;
  $('#camBar').hidden = false; $('#camLabel').textContent = `Camera ${i + 1}/${ann!.cameras.length} · ${c.time.toFixed(1)} s`;
  document.querySelectorAll('#strip img').forEach((el, k) => el.classList.toggle('on', k === i));
}
function exitCam() {
  $('#overlay').style.display = 'none'; $('#camBar').hidden = true; viewer?.exitView();
  document.querySelectorAll('#strip img').forEach(el => el.classList.remove('on'));
}
$('#exitCam').onclick = exitCam;
$<HTMLInputElement>('#overlayOp').oninput = e => $('#overlay').style.opacity = (e.target as HTMLInputElement).value;

function renderModels() {
  const models: any[] = (ann as any).models ?? [];
  $('#models').innerHTML = models.length ? models.map(m => `<div class="model"><b>${esc(m.role)}</b> <code>${esc(m.model)}</code>
    <small>Weights: ${esc(m.weights_license)}</small><small>Training data: ${esc(m.training_data)}</small></div>`).join('')
    : '<small class="muted">Not recorded for this job (created before provenance tracking).</small>';
}

function renderExports() {
  const job = jobs.find(j => j.id === viewerJob)!;
  const base = job.name.replace(/[^\w.-]+/g, '_');
  const have = new Set((ann as any).files ?? EXPORTS.map(e => e[0]));
  $('#exports').innerHTML = EXPORTS.filter(([f]) => have.has(f)).map(([f, l]) => `<button data-f="${f}">${l}</button>`).join('')
    + '<button data-colmap>COLMAP model</button><button data-shot>Screenshot · PNG</button>';
  document.querySelectorAll<HTMLElement>('#exports [data-f]').forEach(b => b.onclick = async () => {
    const [f, l, ext] = EXPORTS.find(e => e[0] === b.dataset.f)!;
    const dest = await save({ defaultPath: `${base}_${f}`, filters: [{ name: l, extensions: [ext] }] });
    if (dest) { await call('export_output', { id: viewerJob, rel: f, dest }); toast(`Saved ${dest}`); }
  });
  $('[data-colmap]').onclick = async () => {
    const dir = await open({ directory: true, title: 'Choose a folder for the COLMAP model + frames' });
    if (!dir || Array.isArray(dir)) return;
    const d = `${dir}${sep()}${base}_colmap`;
    await call('export_output', { id: viewerJob, rel: 'colmap', dest: `${d}${sep()}colmap` });
    await call('export_output', { id: viewerJob, rel: 'frames', dest: `${d}${sep()}images` });
    toast(`COLMAP model + images exported to ${d} (ready for 3D Gaussian Splatting)`);
  };
  $('[data-shot]').onclick = async () => {
    const dest = await save({ defaultPath: `${base}_view.png`, filters: [{ name: 'PNG', extensions: ['png'] }] });
    if (dest) { await call('save_bytes', { path: dest, bytes: Array.from(await viewer!.screenshot()) }); toast(`Saved ${dest}`); }
  };
}

// ---------------------------------------------------------------- boot
(async () => {
  dataRoot = await call<string>('data_dir');
  await Promise.all([loadVideos(), loadJobs()]);
  const active = jobs.find(j => j.status === 'running');
  if (active) { currentJob = active.id; renderJobs(); }
  if (location.hash) show(location.hash.slice(1)); // e.g. devUrl …/#viewer
  checkEngine();
})();
