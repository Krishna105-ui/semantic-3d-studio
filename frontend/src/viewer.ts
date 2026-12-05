import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { DropInViewer, SceneFormat } from '@mkkellogg/gaussian-splats-3d';
import { filterPly } from './plyfilter';

export interface Camera { frame: string; time: number; cam: number; width: number; height: number; K: number[][]; world_from_camera: number[][] }
export interface Annotations {
  legend: { id: number; name: string; color: number[]; thing: boolean }[];
  class_stats: { id: number; name: string; area: number; points: number; mean_conf: number }[];
  objects: { id: number; class_id: number; class: string; points: number; center: number[]; size: number[] }[];
  cameras: Camera[];
  metrics: Record<string, any>;
}
export type ColorMode = 'rgb' | 'semantic' | 'blend' | 'confidence';

interface Layer { obj: THREE.Mesh | THREE.Points; rgb: Float32Array; labels: Uint8Array; conf: Uint8Array; index?: ArrayLike<number> }

/** Interactive semantic map viewer: mesh + point cloud, class/confidence filtering, camera trajectory, view-through-camera. */
export class Viewer {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(60, 1, 0.01, 2000);
  controls: OrbitControls;
  mesh?: Layer; points?: Layer;
  cams = new THREE.Group(); boxes = new THREE.Group(); grid?: THREE.GridHelper;
  ann?: Annotations;
  mode: ColorMode = 'rgb';
  visible = new Set<number>();
  minConf = 0;
  scale = 1;
  onCameraPick?: (i: number) => void;
  private camCenters?: THREE.Points;
  /** true while looking through a source camera: orbit controls would remove the camera roll */
  locked = false;
  private showCams = true;
  private keys = new Set<string>();
  private lit = new THREE.Group();
  /** photoreal Gaussian splats (optional output of a job) */
  splats?: any;
  hasSplats = false;
  splatsOn = false;
  /** file + visible classes of the splats on screen */
  private splatKey = '';
  /** raw PLY bytes of the last splat file + one class id per splat row (splat_labels.u8) */
  private splatSrc?: { file: string; bytes: Uint8Array<ArrayBuffer> };
  private splatLabels?: Uint8Array;
  private splatTimer?: number;
  private url?: (rel: string) => string;
  /** two-click distance measurement on the mesh (metres when the map has a metric scale) */
  measuring = false;
  onMeasure?: (text: string) => void;
  private marks = new THREE.Group();
  private ends: THREE.Vector3[] = [];

  constructor(private host: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(devicePixelRatio);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.append(this.renderer.domElement);
    this.scene.background = new THREE.Color(0x06080c);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.lit.add(new THREE.HemisphereLight(0xffffff, 0x404050, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(3, 8, 4); this.lit.add(sun);
    this.scene.add(this.cams, this.boxes, this.lit, this.marks);
    new ResizeObserver(() => this.resize()).observe(host);
    addEventListener('keydown', e => { if (!(e.target instanceof HTMLInputElement)) this.keys.add(e.key.toLowerCase()); });
    addEventListener('keyup', e => this.keys.delete(e.key.toLowerCase()));
    this.renderer.domElement.addEventListener('click', e => this.pick(e));
    const loop = () => { requestAnimationFrame(loop); if (!this.locked) { this.fly(); this.controls.update(); } this.renderer.render(this.scene, this.camera); };
    loop();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  clear() {
    for (const l of [this.mesh, this.points]) if (l) { l.obj.geometry.dispose(); this.scene.remove(l.obj); }
    this.mesh = this.points = undefined;
    for (const g of [this.cams, this.boxes]) { g.traverse(o => (o as THREE.Mesh).geometry?.dispose()); g.clear(); }
    if (this.grid) this.scene.remove(this.grid);
    this.clearMeasure();
    this.dropSplats();
  }

  private dropSplats() {
    if (!this.splats) return;
    this.scene.remove(this.splats);
    this.splats.dispose();
    this.splats = undefined;
    this.splatKey = '';
  }

  /** Show splats.ply (photo) or splats_semantic.ply (class colours) without the hidden classes; no-op when unchanged. */
  async showSplats(on: boolean) {
    const file = !on || !this.hasSplats ? '' : this.mode === 'rgb' ? 'splats.ply' : 'splats_semantic.ply';
    const key = file && `${file}|${[...this.visible].sort((a, b) => a - b)}`;
    if (key === this.splatKey) return;
    this.dropSplats();
    if (!file || !this.url) return;
    this.splatKey = key;
    const ply = await this.visibleSplats(file);
    if (this.splatKey !== key || !ply) return; // superseded, or every class hidden
    const src = URL.createObjectURL(new Blob([ply]));
    // no SharedArrayBuffer: the WebView is not cross-origin isolated
    const v = new DropInViewer({ sharedMemoryForWorkers: false, sphericalHarmonicsDegree: 2, gpuAcceleratedSort: false });
    this.splats = v;
    try {
      await v.addSplatScene(src, { format: SceneFormat.Ply, showLoadingUI: false, progressiveLoad: false, splatAlphaRemovalThreshold: 5 });
    } finally { URL.revokeObjectURL(src); }
    if (this.splats === v) this.scene.add(v); else v.dispose(); // a newer request replaced this one
  }

  /** The splat PLY without the hidden classes (splat_labels.u8 holds one class id per splat row). */
  private async visibleSplats(file: string): Promise<Uint8Array<ArrayBuffer> | null> {
    const get = async (rel: string) => new Uint8Array(await (await fetch(this.url!(rel))).arrayBuffer());
    if (this.splatSrc?.file !== file) this.splatSrc = { file, bytes: await get(file) };
    this.splatLabels ??= await get('splat_labels.u8');
    return filterPly(this.splatSrc.bytes, this.splatLabels, this.visible);
  }

  async load(url: (rel: string) => string, ann: Annotations) {
    this.clear();
    this.ann = ann;
    this.url = url;
    this.splatSrc = this.splatLabels = undefined;
    this.hasSplats = !!ann.metrics.splat;
    // dollhouse view: indoor ceilings hide everything when seen from above (toggle back in the class list)
    this.visible = new Set(ann.legend.filter(c => c.name !== 'ceiling').map(c => c.id));
    const bytes = async (rel: string) => new Uint8Array(await (await fetch(url(rel))).arrayBuffer());
    const loader = new PLYLoader();
    const [mg, ml, mc, pg, pl, pc] = await Promise.all([
      loader.loadAsync(url('mesh.ply')), bytes('mesh_labels.u8'), bytes('mesh_conf.u8'),
      loader.loadAsync(url('points.ply')), bytes('points_labels.u8'), bytes('points_conf.u8'),
    ]);
    this.scale = ann.metrics.voxel_size;
    const mesh = new THREE.Mesh(mg, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    this.mesh = { obj: mesh, rgb: (mg.getAttribute('color').array as Float32Array).slice(), labels: ml, conf: mc, index: mg.getIndex()!.array.slice() };
    const pts = new THREE.Points(pg, new THREE.PointsMaterial({ vertexColors: true, size: this.scale * 1.5 }));
    this.points = { obj: pts, rgb: (pg.getAttribute('color').array as Float32Array).slice(), labels: pl, conf: pc };
    pts.visible = false;
    this.scene.add(mesh, pts);
    this.buildCameras(ann.cameras);
    this.buildBoxes();
    const box = new THREE.Box3().setFromObject(mesh);
    const size = box.getSize(new THREE.Vector3()).length();
    this.grid = new THREE.GridHelper(Math.ceil(size * 1.5), 30, 0x334155, 0x1e2633);
    this.scene.add(this.grid);
    this.camera.near = size / 2000; this.camera.far = size * 20;
    this.recolor();
    this.home();
  }

  home() {
    if (!this.mesh) return;
    this.exitView();
    const box = new THREE.Box3().setFromObject(this.mesh.obj);
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()).length();
    this.camera.fov = 55; this.camera.aspect = this.host.clientWidth / Math.max(1, this.host.clientHeight);
    this.camera.position.copy(c).add(new THREE.Vector3(0.5, 0.8, 0.9).multiplyScalar(s * 0.6));
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(c);
  }

  setLayer(name: string, on: boolean) {
    if (name === 'mesh' && this.mesh) this.mesh.obj.visible = on;
    if (name === 'points' && this.points) this.points.obj.visible = on;
    if (name === 'cameras') { this.showCams = on; this.cams.visible = on && !this.locked; }
    if (name === 'boxes') this.boxes.visible = on;
    if (name === 'grid' && this.grid) this.grid.visible = on;
    if (name === 'splats') { this.splatsOn = on; this.showSplats(on).catch(e => console.error('splats', e)); }
    if (name === 'shaded' && this.mesh) {
      const old = this.mesh.obj.material as THREE.Material;
      this.mesh.obj.material = on
        ? new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, side: THREE.DoubleSide })
        : new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
      old.dispose();
    }
  }

  setPointSize(k: number) { if (this.points) (this.points.obj.material as THREE.PointsMaterial).size = this.scale * k; }

  recolor() {
    if (!this.ann) return;
    const pal = this.ann.legend.map(c => c.color.map(v => (v / 255) ** 2.2)); // sRGB -> linear like PLY colours
    for (const l of [this.mesh, this.points]) {
      if (!l) continue;
      const col = l.obj.geometry.getAttribute('color') as THREE.BufferAttribute;
      const out = col.array as Float32Array;
      for (let i = 0; i < l.labels.length; i++) {
        const s = pal[l.labels[i]] ?? pal[0], r = l.rgb, o = i * 3, c = l.conf[i] / 255;
        if (this.mode === 'rgb') { out[o] = r[o]; out[o + 1] = r[o + 1]; out[o + 2] = r[o + 2]; }
        else if (this.mode === 'semantic') { out[o] = s[0]; out[o + 1] = s[1]; out[o + 2] = s[2]; }
        else if (this.mode === 'blend') { for (let k = 0; k < 3; k++) out[o + k] = 0.55 * r[o + k] + 0.45 * s[k]; }
        else { out[o] = (1 - c) ** 1.5; out[o + 1] = c ** 1.5 * 0.85; out[o + 2] = 0.15; }
      }
      col.needsUpdate = true;
    }
    this.filter();
  }

  /** Hide classes / low-confidence geometry by rebuilding the index buffers. */
  filter() {
    const keep = (l: Layer, i: number) => this.visible.has(l.labels[i]) && l.conf[i] >= this.minConf * 255;
    if (this.mesh?.index) {
      const src = this.mesh.index, idx: number[] = [];
      for (let t = 0; t < src.length; t += 3)
        if (keep(this.mesh, src[t]) && keep(this.mesh, src[t + 1]) && keep(this.mesh, src[t + 2])) idx.push(src[t], src[t + 1], src[t + 2]);
      this.mesh.obj.geometry.setIndex(idx);
    }
    if (this.points) {
      const idx: number[] = [];
      for (let i = 0; i < this.points.labels.length; i++) if (keep(this.points, i)) idx.push(i);
      this.points.obj.geometry.setIndex(idx);
    }
    for (const b of this.boxes.children) b.visible = this.visible.has(b.userData.cls);
    if (this.splatsOn) { // debounced: a double-click (solo) fires two clicks first, and each reload re-sorts all splats
      clearTimeout(this.splatTimer);
      this.splatTimer = window.setTimeout(() => this.showSplats(true).catch(e => console.error('splats', e)), 200);
    }
  }

  private buildCameras(cams: Camera[]) {
    const s = this.scale * 12, seg: number[] = [], path: number[] = [], centers: number[] = [];
    for (const c of cams) {
      const W = c.world_from_camera, K = c.K;
      const tx = (p: number[]) => [0, 1, 2].map(r => W[r][0] * p[0] + W[r][1] * p[1] + W[r][2] * p[2] + W[r][3]);
      const o = tx([0, 0, 0]);
      const corners = [[0, 0], [c.width, 0], [c.width, c.height], [0, c.height]].map(([u, v]) => tx([(u - K[0][2]) / K[0][0] * s, (v - K[1][2]) / K[1][1] * s, s]));
      for (let i = 0; i < 4; i++) seg.push(...o, ...corners[i], ...corners[i], ...corners[(i + 1) % 4]);
      path.push(...o); centers.push(...o);
    }
    const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
    this.cams.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xffb84d, transparent: true, opacity: 0.75 })));
    const pg = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(path, 3));
    this.cams.add(new THREE.Line(pg, new THREE.LineBasicMaterial({ color: 0xff6a3d })));
    const cg = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(centers, 3));
    this.camCenters = new THREE.Points(cg, new THREE.PointsMaterial({ color: 0xffd28a, size: s * 0.35 }));
    this.cams.add(this.camCenters);
  }

  private buildBoxes() {
    for (const o of this.ann!.objects) {
      const col = this.ann!.legend[o.class_id].color;
      const c = new THREE.Vector3(...o.center), h = new THREE.Vector3(...o.size).multiplyScalar(0.5);
      const helper = new THREE.Box3Helper(new THREE.Box3(c.clone().sub(h), c.clone().add(h)), new THREE.Color(`rgb(${col.join(',')})`));
      helper.userData = { cls: o.class_id, id: o.id };
      this.boxes.add(helper);
    }
    this.boxes.visible = false;
  }

  focus(center: number[], size: number[]) {
    const c = new THREE.Vector3(...center), d = Math.max(...size, this.scale * 20) * 2.2;
    this.camera.position.copy(c).add(new THREE.Vector3(0.6, 0.7, 0.8).normalize().multiplyScalar(d));
    this.controls.target.copy(c);
  }

  /** Put the virtual camera exactly where the real camera was (OpenCV -> three.js axes), matching its field of view. */
  viewFrom(i: number) {
    const c = this.ann!.cameras[i], W = c.world_from_camera, K = c.K;
    const m = new THREE.Matrix4().set(
      W[0][0], -W[0][1], -W[0][2], W[0][3],
      W[1][0], -W[1][1], -W[1][2], W[1][3],
      W[2][0], -W[2][1], -W[2][2], W[2][3], 0, 0, 0, 1);
    const pos = new THREE.Vector3(), q = new THREE.Quaternion();
    m.decompose(pos, q, new THREE.Vector3());
    const aspect = this.host.clientWidth / this.host.clientHeight, imgAspect = c.width / c.height;
    const vfov = aspect >= imgAspect
      ? 2 * Math.atan(c.height / 2 / K[1][1])
      : 2 * Math.atan(c.width / 2 / K[0][0] / aspect);
    this.camera.fov = THREE.MathUtils.radToDeg(vfov);
    this.camera.position.copy(pos);
    this.camera.quaternion.copy(q);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(pos).add(new THREE.Vector3(0, 0, -1).applyQuaternion(q).multiplyScalar(this.scale * 30));
    this.locked = true; this.controls.enabled = false; this.cams.visible = false;
  }

  exitView() {
    this.locked = false; this.controls.enabled = true; this.cams.visible = this.showCams;
    this.camera.fov = 55; this.camera.updateProjectionMatrix();
  }

  private pick(e: MouseEvent) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.params.Points = { threshold: this.scale * 6 };
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), this.camera);
    if (this.measuring) { // hits the mesh even when only splats are shown: both share one frame; hidden classes are skipped
      const p = this.mesh && ray.intersectObject(this.mesh.obj)[0]?.point;
      if (p) this.addMark(p);
      return;
    }
    if (!this.camCenters || !this.cams.visible) return;
    const hit = ray.intersectObject(this.camCenters)[0];
    if (hit?.index !== undefined) this.onCameraPick?.(hit.index);
  }

  private addMark(p: THREE.Vector3) {
    if (this.ends.length === 2) this.clearMeasure();
    this.ends.push(p.clone());
    const mat = new THREE.MeshBasicMaterial({ color: 0x3de0ff, depthTest: false });
    const dot = new THREE.Mesh(new THREE.SphereGeometry(this.scale * 1.5, 12, 8), mat);
    dot.position.copy(p); dot.renderOrder = 10; this.marks.add(dot);
    if (this.ends.length < 2) return this.onMeasure?.('Click the second point');
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(this.ends), new THREE.LineBasicMaterial({ color: 0x3de0ff, depthTest: false }));
    line.renderOrder = 10; this.marks.add(line);
    const [a, b] = this.ends, d = a.distanceTo(b), dy = Math.abs(b.y - a.y), units = String(this.ann?.metrics.units ?? '');
    this.onMeasure?.(units.startsWith('metres')
      ? `${units.includes('approx') ? '≈ ' : ''}${d.toFixed(2)} m · height difference ${dy.toFixed(2)} m`
      : `${d.toFixed(3)} units (relative scale: give a camera height when creating the job for metres)`);
  }

  clearMeasure() { this.marks.traverse(o => (o as THREE.Mesh).geometry?.dispose()); this.marks.clear(); this.ends = []; }

  private fly() {
    if (!this.keys.size || !this.mesh) return;
    const step = this.scale * 2, f = new THREE.Vector3(), rgt = new THREE.Vector3();
    this.camera.getWorldDirection(f);
    rgt.crossVectors(f, this.camera.up).normalize();
    const d = new THREE.Vector3();
    if (this.keys.has('w')) d.add(f); if (this.keys.has('s')) d.sub(f);
    if (this.keys.has('d')) d.add(rgt); if (this.keys.has('a')) d.sub(rgt);
    if (this.keys.has('e')) d.y += 1; if (this.keys.has('q')) d.y -= 1;
    if (!d.lengthSq()) return;
    d.normalize().multiplyScalar(step);
    this.camera.position.add(d); this.controls.target.add(d);
  }

  async screenshot(): Promise<Uint8Array> {
    this.renderer.render(this.scene, this.camera);
    const blob = await new Promise<Blob>(res => this.renderer.domElement.toBlob(b => res(b!), 'image/png'));
    return new Uint8Array(await blob.arrayBuffer());
  }
}
