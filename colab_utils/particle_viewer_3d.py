"""Buffered Three.js 3D particle/voxel viewer for Google Colab."""

from __future__ import annotations

import base64
import json
import re
from typing import Callable

import numpy as np


def pack_particle_frame(
    pos_np: np.ndarray,
    color_val_np: np.ndarray,
    pos_scale: float = 60.0,
    val_min: float = 0.0,
    val_max: float = 45.0,
    group_np: np.ndarray | None = None,
) -> dict:
    """Quantize 3D positions (int16) and scalar color values (uint8) into base64 strings."""
    pos_arr = np.asarray(pos_np, dtype=np.float32)
    val_arr = np.asarray(color_val_np, dtype=np.float32)
    n = int(pos_arr.shape[0])

    pos_i16 = np.clip(
        np.rint(pos_arr * (32767.0 / float(pos_scale))), -32767, 32767
    ).astype("<i2")

    span = max(float(val_max) - float(val_min), 1e-8)
    val_u8 = np.clip(
        np.rint((val_arr - float(val_min)) * (255.0 / span)), 0, 255
    ).astype(np.uint8)

    pkt = {
        "n": n,
        "pos_b64": base64.b64encode(pos_i16.tobytes()).decode("ascii"),
        "val_b64": base64.b64encode(val_u8.tobytes()).decode("ascii"),
        "pos_scale": float(pos_scale),
    }
    if group_np is not None:
        grp_u8 = np.asarray(group_np, dtype=np.uint8)
        pkt["grp_b64"] = base64.b64encode(grp_u8.tobytes()).decode("ascii")
    return pkt


_HTML_TEMPLATE = r"""
<style>
  #__UID__-root {
    display: flex;
    flex-direction: row;
    gap: 12px;
    background: #0b0f19;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #1e293b;
    box-sizing: border-box;
    max-width: 100%;
  }
  #__UID__-panel {
    width: 260px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: #111827;
    padding: 12px;
    border-radius: 8px;
    border: 1px solid #1f2937;
    font-size: 12px;
    box-sizing: border-box;
  }
  #__UID__-panel h3 {
    margin: 0 0 2px 0;
    font-size: 14px;
    color: #f8fafc;
  }
  #__UID__-panel .sub {
    color: #94a3b8;
    font-size: 11px;
  }
  .__UID__-row { display: flex; gap: 8px; }
  .__UID__-btn {
    flex: 1;
    padding: 7px 10px;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    font-size: 12px;
    cursor: pointer;
    color: #f8fafc;
  }
  .__UID__-btn:hover { opacity: 0.88; }
  #__UID__-toggle { background: #0284c7; }
  #__UID__-toggle.paused { background: #16a34a; }
  #__UID__-reset { background: #334155; }
  .__UID__-ctrl { display: flex; flex-direction: column; gap: 3px; }
  .__UID__-ctrl label {
    display: flex;
    justify-content: space-between;
    color: #cbd5e1;
  }
  .__UID__-ctrl span.val {
    color: #38bdf8;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
  }
  .__UID__-ctrl input[type="range"] {
    width: 100%;
    accent-color: #38bdf8;
    margin: 0;
    cursor: pointer;
  }
  #__UID__-stats {
    background: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 8px 10px;
    display: grid;
    grid-template-columns: 1fr auto;
    row-gap: 4px;
    column-gap: 8px;
    font-variant-numeric: tabular-nums;
  }
  #__UID__-stats .k { color: #94a3b8; }
  #__UID__-stats .v { color: #f8fafc; font-weight: 600; text-align: right; }
  #__UID__-bufbar-bg {
    height: 6px;
    border-radius: 3px;
    background: #1e293b;
    overflow: hidden;
  }
  #__UID__-bufbar {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #0284c7, #22c55e);
    transition: width 0.12s linear;
  }
  #__UID__-error {
    display: none;
    background: #450a0a;
    color: #fecaca;
    border: 1px solid #991b1b;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11px;
    word-break: break-word;
  }
  #__UID__-wrap {
    flex: 1;
    min-width: 300px;
    height: __HEIGHT__px;
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #1f2937;
    background: #050814;
  }
  #__UID__-badge {
    position: absolute;
    top: 8px;
    right: 10px;
    background: rgba(11, 15, 25, 0.78);
    color: #38bdf8;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
    border: 1px solid #1e293b;
    pointer-events: none;
  }
  #__UID__-hint {
    position: absolute;
    bottom: 8px;
    left: 10px;
    background: rgba(11, 15, 25, 0.72);
    color: #94a3b8;
    font-size: 11px;
    padding: 4px 8px;
    border-radius: 5px;
    pointer-events: none;
  }
</style>

<div id="__UID__-root">
  <div id="__UID__-panel">
    <div>
      <h3 id="__UID__-title"></h3>
      <div class="sub">Buffered chunk stream &bull; 60 FPS WebGL camera</div>
    </div>

    <div class="__UID__-row">
      <button id="__UID__-toggle" class="__UID__-btn">Pause</button>
      <button id="__UID__-reset" class="__UID__-btn">Reset</button>
    </div>

    <div id="__UID__-sliders"></div>
    <div id="__UID__-opacities"></div>

    <div>
      <div style="display:flex;justify-content:space-between;color:#94a3b8;font-size:10px;margin-bottom:3px;">
        <span>Frame Buffer</span><span id="__UID__-buftxt">0</span>
      </div>
      <div id="__UID__-bufbar-bg"><div id="__UID__-bufbar"></div></div>
    </div>

    <div id="__UID__-stats"></div>
    <div id="__UID__-error"></div>
  </div>

  <div id="__UID__-wrap">
    <div id="__UID__-badge">Initializing...</div>
    <div id="__UID__-hint">Left-drag: Orbit &bull; Scroll: Zoom &bull; Right-drag: Pan</div>
  </div>
</div>

<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
  }
}
</script>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const CFG = __CONFIG_JSON__;
const UID = CFG.uid;
const wrapEl = document.getElementById(`${UID}-wrap`);
const titleEl = document.getElementById(`${UID}-title`);
const badgeEl = document.getElementById(`${UID}-badge`);
const errEl = document.getElementById(`${UID}-error`);
const toggleBtn = document.getElementById(`${UID}-toggle`);
const resetBtn = document.getElementById(`${UID}-reset`);
const slidersEl = document.getElementById(`${UID}-sliders`);
const opacitiesEl = document.getElementById(`${UID}-opacities`);
const statsEl = document.getElementById(`${UID}-stats`);
const bufBarEl = document.getElementById(`${UID}-bufbar`);
const bufTxtEl = document.getElementById(`${UID}-buftxt`);

titleEl.textContent = CFG.title;

function showError(msg) {
  errEl.style.display = 'block';
  errEl.textContent = msg;
}

// Build parameter sliders
const sliderInputs = {};
const paramValues = {};
for (const s of CFG.sliders) {
  paramValues[s.id] = s.value;
  const div = document.createElement('div');
  div.className = `${UID}-ctrl`;
  const lbl = document.createElement('label');
  const nameSpan = document.createElement('span');
  nameSpan.textContent = s.label;
  const valSpan = document.createElement('span');
  valSpan.className = 'val';
  const decimals = s.step < 1 ? (s.step < 0.1 ? 2 : 1) : 0;
  valSpan.textContent = Number(s.value).toFixed(decimals);
  lbl.appendChild(nameSpan);
  lbl.appendChild(valSpan);

  const inp = document.createElement('input');
  inp.type = 'range';
  inp.min = s.min;
  inp.max = s.max;
  inp.step = s.step;
  inp.value = s.value;
  inp.addEventListener('input', () => {
    const v = parseFloat(inp.value);
    paramValues[s.id] = v;
    valSpan.textContent = v.toFixed(decimals);
    if (CFG.box_slider_id && s.id === CFG.box_slider_id) {
      updateBoxVisual(v);
    }
    flushBuffer();
  });

  div.appendChild(lbl);
  div.appendChild(inp);
  slidersEl.appendChild(div);
  sliderInputs[s.id] = inp;
}

// Optional client-side group opacity sliders (e.g., Ising Spin-Up / Spin-Down)
const groupOpacity = {};
for (const og of CFG.opacity_groups) {
  groupOpacity[og.group] = og.value;
  const div = document.createElement('div');
  div.className = `${UID}-ctrl`;
  const lbl = document.createElement('label');
  const nameSpan = document.createElement('span');
  nameSpan.textContent = og.label;
  const valSpan = document.createElement('span');
  valSpan.className = 'val';
  valSpan.textContent = Number(og.value).toFixed(2);
  lbl.appendChild(nameSpan);
  lbl.appendChild(valSpan);

  const inp = document.createElement('input');
  inp.type = 'range';
  inp.min = 0.0;
  inp.max = 1.0;
  inp.step = 0.05;
  inp.value = og.value;
  inp.addEventListener('input', () => {
    const v = parseFloat(inp.value);
    groupOpacity[og.group] = v;
    valSpan.textContent = v.toFixed(2);
    if (lastAppliedPacket) applyPacket(lastAppliedPacket);
  });

  div.appendChild(lbl);
  div.appendChild(inp);
  opacitiesEl.appendChild(div);
}

// Colormap LUT (Plasma)
const PLASMA_STOPS = [
  [0.00, 0x0d, 0x08, 0x87],
  [0.20, 0x6a, 0x00, 0xa8],
  [0.42, 0xb1, 0x2a, 0x90],
  [0.64, 0xe1, 0x64, 0x62],
  [0.84, 0xfc, 0xa6, 0x36],
  [1.00, 0xf0, 0xf9, 0x21],
];
const LUT = Array.from({ length: 256 }, (_, i) => {
  const t = i / 255;
  let a = PLASMA_STOPS[0];
  let b = PLASMA_STOPS[PLASMA_STOPS.length - 1];
  for (let k = 0; k < PLASMA_STOPS.length - 1; k++) {
    if (t >= PLASMA_STOPS[k][0] && t <= PLASMA_STOPS[k + 1][0]) {
      a = PLASMA_STOPS[k];
      b = PLASMA_STOPS[k + 1];
      break;
    }
  }
  const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-6);
  return new THREE.Color().setRGB(
    (a[1] + (b[1] - a[1]) * f) / 255,
    (a[2] + (b[2] - a[2]) * f) / 255,
    (a[3] + (b[3] - a[3]) * f) / 255
  );
});

// Stats UI helper
const statEls = {};
function setStat(key, val) {
  if (!statEls[key]) {
    const k = document.createElement('span');
    k.className = 'k';
    k.textContent = key;
    const v = document.createElement('span');
    v.className = 'v';
    statsEl.appendChild(k);
    statsEl.appendChild(v);
    statEls[key] = v;
  }
  statEls[key].textContent = val;
}
setStat('Camera FPS', '-');
setStat('Play FPS', '-');
setStat('Chunk ms', '-');

// Three.js Scene
const scene = new THREE.Scene();
scene.background = new THREE.Color('#050814');

const width = Math.max(wrapEl.clientWidth, 300);
const height = Math.max(wrapEl.clientHeight, 300);
const camera = new THREE.PerspectiveCamera(45, width / height, 0.5, 600);
camera.position.set(CFG.camera_pos[0], CFG.camera_pos[1], CFG.camera_pos[2]);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(width, height);
wrapEl.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.9));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.3);
keyLight.position.set(60, 80, 50);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
rimLight.position.set(-50, -30, -60);
scene.add(rimLight);

// Optional wireframe bounding box
let boxLines = null;
let floorGrid = null;
if (CFG.box_slider_id || CFG.box_size) {
  const boxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(2, 2, 2));
  const boxMat = new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.65 });
  boxLines = new THREE.LineSegments(boxGeo, boxMat);
  scene.add(boxLines);

  floorGrid = new THREE.GridHelper(60, 12, 0x334155, 0x1e293b);
  scene.add(floorGrid);
}

function updateBoxVisual(size) {
  if (!boxLines) return;
  boxLines.scale.set(size, size, size);
  floorGrid.position.y = -size;
  floorGrid.scale.setScalar(size / 30.0);
}
if (CFG.box_slider_id) {
  updateBoxVisual(paramValues[CFG.box_slider_id]);
} else if (CFG.box_size) {
  updateBoxVisual(CFG.box_size);
}

// Instanced mesh (spheres or cubes)
const geo = CFG.mode === 'cubes'
  ? new THREE.BoxGeometry(CFG.radius, CFG.radius, CFG.radius)
  : new THREE.IcosahedronGeometry(CFG.radius, 1);
const mat = new THREE.MeshStandardMaterial({
  color: 0xffffff,
  roughness: 0.3,
  metalness: 0.12,
});

let mesh = null;
let currentN = 0;
const dummy = new THREE.Object3D();

function ensureMesh(n) {
  if (mesh && currentN === n) return;
  if (mesh) {
    scene.remove(mesh);
    mesh.dispose();
  }
  mesh = new THREE.InstancedMesh(geo, mat, n);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  scene.add(mesh);
  currentN = n;
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

let lastAppliedPacket = null;
function applyPacket(pkt) {
  lastAppliedPacket = pkt;
  ensureMesh(pkt.n);
  const posBytes = b64ToBytes(pkt.pos_b64);
  const posI16 = new Int16Array(posBytes.buffer, posBytes.byteOffset, pkt.n * 3);
  const valU8 = b64ToBytes(pkt.val_b64);
  const grpU8 = pkt.grp_b64 ? b64ToBytes(pkt.grp_b64) : null;
  const scale = pkt.pos_scale / 32767.0;

  for (let i = 0; i < pkt.n; i++) {
    const j = i * 3;
    let s = 1.0;
    if (grpU8 !== null && groupOpacity.hasOwnProperty(grpU8[i])) {
      s = groupOpacity[grpU8[i]];
    }
    dummy.position.set(posI16[j] * scale, posI16[j + 1] * scale, posI16[j + 2] * scale);
    dummy.scale.setScalar(s <= 0.01 ? 0.0 : s);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
    mesh.setColorAt(i, LUT[valU8[i]]);
  }
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;

  if (pkt.telemetry) {
    for (const [k, v] of Object.entries(pkt.telemetry)) {
      setStat(k, String(v));
    }
  }
  badgeEl.textContent = `N=${pkt.n} • ${CFG.mode}`;
}

applyPacket(CFG.initial_packet);

const ro = new ResizeObserver(() => {
  const w = Math.max(wrapEl.clientWidth, 300);
  const h = Math.max(wrapEl.clientHeight, 300);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});
ro.observe(wrapEl);

// --- YouTube-style buffered chunk streaming ---
const hasColab = Boolean(window.google && google.colab && google.colab.kernel && google.colab.kernel.invokeFunction);
const frameQueue = [];
let generation = 0;
let playing = hasColab;
let fetching = false;
let lastChunkMs = 0;
let emaRttMs = null;

const MAX_BUF_BAR = Math.max(CFG.high_water + CFG.chunk_size, 36);
function updateBufferUI() {
  const n = frameQueue.length;
  bufTxtEl.textContent = `${n} frames` + (fetching ? ' (buffering...)' : '');
  const pct = Math.min(100, (n / MAX_BUF_BAR) * 100);
  bufBarEl.style.width = `${pct}%`;
}

function flushBuffer() {
  generation++;
  frameQueue.length = 0;
  updateBufferUI();
  if (playing) maybeFetchChunk();
}

async function maybeFetchChunk() {
  if (!hasColab || !playing || fetching) return;
  if (frameQueue.length >= CFG.high_water) return;

  const myGen = generation;
  const tReq = performance.now();
  fetching = true;
  updateBufferUI();
  try {
    const res = await google.colab.kernel.invokeFunction(
      `${CFG.callback_prefix}.chunk`,
      [Object.assign({}, paramValues), CFG.chunk_size],
      {}
    );
    const rttMs = performance.now() - tReq;
    emaRttMs = emaRttMs === null ? rttMs : 0.7 * emaRttMs + 0.3 * rttMs;
    if (myGen === generation && playing) {
      const payload = res.data['application/json'];
      lastChunkMs = payload.chunk_ms || 0;
      setStat('Chunk ms', `${lastChunkMs.toFixed(1)} ms`);
      for (const f of payload.frames) {
        if (payload.telemetry && !f.telemetry) {
          f.telemetry = payload.telemetry;
        }
        frameQueue.push(f);
      }
    }
  } catch (e) {
    playing = false;
    syncToggleUI();
    showError(`Chunk fetch error: ${e}`);
  } finally {
    fetching = false;
    updateBufferUI();
    if (playing && frameQueue.length < CFG.high_water) {
      maybeFetchChunk();
    }
  }
}

function syncToggleUI() {
  toggleBtn.textContent = playing ? 'Pause' : 'Play';
  toggleBtn.classList.toggle('paused', !playing);
}

toggleBtn.addEventListener('click', () => {
  if (!hasColab) return;
  playing = !playing;
  syncToggleUI();
  if (playing) maybeFetchChunk();
});

resetBtn.addEventListener('click', async () => {
  if (!hasColab) return;
  generation++;
  frameQueue.length = 0;
  updateBufferUI();
  try {
    const res = await google.colab.kernel.invokeFunction(
      `${CFG.callback_prefix}.reset`,
      [Object.assign({}, paramValues)],
      {}
    );
    applyPacket(res.data['application/json']);
    if (playing) maybeFetchChunk();
  } catch (e) {
    showError(`Reset error: ${e}`);
  }
});

// Decoupled 60 FPS WebGL camera loop + paced playback from FIFO buffer
let camFrames = 0;
let playFrames = 0;
let lastStatTime = performance.now();
let lastPlayTime = performance.now();

function currentPlayIntervalMs() {
  const maxFps = Math.max(CFG.playback_fps, 1);
  if (emaRttMs === null) return 1000.0 / maxFps;
  const prodFps = (CFG.chunk_size * 1000.0) / Math.max(emaRttMs, 50.0);
  // Keep a safety cushion so the buffer refills instead of hitting 0
  const cushion = frameQueue.length < CFG.chunk_size ? 0.80 : (frameQueue.length < CFG.high_water ? 0.95 : 1.05);
  const targetFps = Math.max(2.0, Math.min(maxFps, prodFps * cushion));
  return 1000.0 / targetFps;
}

function animate(now) {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
  camFrames++;

  const playIntervalMs = currentPlayIntervalMs();
  if (playing && frameQueue.length > 0 && now - lastPlayTime >= playIntervalMs) {
    const next = frameQueue.shift();
    applyPacket(next);
    playFrames++;
    lastPlayTime = now;
    updateBufferUI();
  }
  if (playing && frameQueue.length < CFG.high_water) {
    maybeFetchChunk();
  }

  if (now - lastStatTime >= 500) {
    const dtSec = (now - lastStatTime) / 1000.0;
    setStat('Camera FPS', `${(camFrames / dtSec).toFixed(0)}`);
    setStat('Play FPS', `${(playFrames / dtSec).toFixed(1)}`);
    camFrames = 0;
    playFrames = 0;
    lastStatTime = now;
  }
}

if (hasColab) {
  syncToggleUI();
  maybeFetchChunk();
} else {
  syncToggleUI();
  showError('Opened outside Google Colab: 3D camera preview works, live chunk streaming requires Colab.');
  badgeEl.textContent = 'Static Preview (Not in Colab)';
}
requestAnimationFrame(animate);
</script>
"""


def show_buffered_particles_3d(
    step_chunk_fn: Callable[[dict, int], dict],
    reset_fn: Callable[[dict], dict],
    initial_packet: dict,
    sliders: list[dict] | None = None,
    title: str = "3D Particle Simulation",
    mode: str = "spheres",
    radius: float = 1.1,
    box_slider_id: str | None = None,
    box_size: float | None = None,
    camera_pos: tuple[float, float, float] = (68.0, 42.0, 86.0),
    opacity_groups: list[dict] | None = None,
    height: int = 580,
    chunk_size: int = 18,
    low_water: int = 12,
    high_water: int | None = None,
    playback_fps: int = 28,
    callback_prefix: str = "p3d",
) -> None:
    """Display a buffered Three.js 3D particle/voxel simulation inside Google Colab."""
    uid = re.sub(r"[^A-Za-z0-9_]", "_", callback_prefix)

    try:
        from IPython.display import HTML, JSON, display
    except ImportError as exc:
        raise RuntimeError("show_buffered_particles_3d requires IPython.") from exc

    def _cb_chunk(params: dict, n_frames: int):
        return JSON(step_chunk_fn(params, int(n_frames)))

    def _cb_reset(params: dict):
        return JSON(reset_fn(params))

    try:
        from google.colab import output as colab_output  # type: ignore

        colab_output.register_callback(f"{callback_prefix}.chunk", _cb_chunk)
        colab_output.register_callback(f"{callback_prefix}.reset", _cb_reset)
    except ImportError:
        pass

    cfg = {
        "uid": uid,
        "title": title,
        "mode": mode,
        "radius": float(radius),
        "sliders": sliders or [],
        "opacity_groups": opacity_groups or [],
        "box_slider_id": box_slider_id,
        "box_size": box_size,
        "camera_pos": list(camera_pos),
        "chunk_size": int(chunk_size),
        "low_water": int(low_water),
        "high_water": int(high_water) if high_water is not None else max(int(chunk_size) * 2, 36),
        "playback_fps": int(playback_fps),
        "callback_prefix": callback_prefix,
        "initial_packet": initial_packet,
    }
    html = (
        _HTML_TEMPLATE.replace("__UID__", uid)
        .replace("__HEIGHT__", str(int(height)))
        .replace("__CONFIG_JSON__", json.dumps(cfg))
    )
    display(HTML(html))

