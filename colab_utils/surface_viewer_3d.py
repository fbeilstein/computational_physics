"""Buffered Three.js 3D surface/heightmap viewer for Google Colab."""

from __future__ import annotations

import base64
import json
import re
from typing import Callable

import numpy as np


def pack_grid_frame(
    grid_2d: np.ndarray,
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> dict:
    """Quantize a 2D heightfield (ny, nx) into int16 base64 payload."""
    arr = np.asarray(grid_2d, dtype=np.float32)
    ny, nx = arr.shape
    span = max(float(vmax) - float(vmin), 1e-8)
    norm = np.clip((arr - float(vmin)) / span * 2.0 - 1.0, -1.0, 1.0)
    z_i16 = np.rint(norm * 32767.0).astype("<i2")
    return {
        "ny": int(ny),
        "nx": int(nx),
        "z_b64": base64.b64encode(z_i16.tobytes()).decode("ascii"),
    }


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
    width: 245px;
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
  #__UID__-panel h3 { margin: 0 0 2px 0; font-size: 14px; color: #f8fafc; }
  #__UID__-panel .sub { color: #94a3b8; font-size: 11px; }
  .__UID__-row { display: flex; gap: 8px; }
  .__UID__-btn {
    flex: 1; padding: 7px 10px; border: none; border-radius: 6px;
    font-weight: 600; font-size: 12px; cursor: pointer; color: #f8fafc;
  }
  #__UID__-toggle { background: #0284c7; }
  #__UID__-toggle.paused { background: #16a34a; }
  #__UID__-reset { background: #334155; }
  .__UID__-ctrl { display: flex; flex-direction: column; gap: 3px; }
  .__UID__-ctrl label { display: flex; justify-content: space-between; color: #cbd5e1; }
  .__UID__-ctrl span.val { color: #38bdf8; font-weight: 600; font-variant-numeric: tabular-nums; }
  .__UID__-ctrl input[type="range"] { width: 100%; accent-color: #38bdf8; margin: 0; }
  #__UID__-stats {
    background: #0b1120; border: 1px solid #1e293b; border-radius: 6px;
    padding: 8px 10px; display: grid; grid-template-columns: 1fr auto;
    row-gap: 4px; column-gap: 8px; font-variant-numeric: tabular-nums;
  }
  #__UID__-stats .k { color: #94a3b8; }
  #__UID__-stats .v { color: #f8fafc; font-weight: 600; text-align: right; }
  #__UID__-bufbar-bg { height: 6px; border-radius: 3px; background: #1e293b; overflow: hidden; }
  #__UID__-bufbar { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #22c55e); }
  #__UID__-wrap {
    flex: 1; min-width: 300px; height: __HEIGHT__px; position: relative;
    border-radius: 8px; overflow: hidden; border: 1px solid #1f2937; background: #050814;
  }
  #__UID__-hint {
    position: absolute; bottom: 8px; left: 10px; background: rgba(11,15,25,0.72);
    color: #94a3b8; font-size: 11px; padding: 4px 8px; border-radius: 5px; pointer-events: none;
  }
</style>

<div id="__UID__-root">
  <div id="__UID__-panel">
    <div>
      <h3 id="__UID__-title"></h3>
      <div class="sub">Buffered 3D surface &bull; 60 FPS camera</div>
    </div>
    <div class="__UID__-row">
      <button id="__UID__-toggle" class="__UID__-btn">Pause</button>
      <button id="__UID__-reset" class="__UID__-btn">Reset</button>
    </div>
    <div id="__UID__-sliders"></div>
    <div>
      <div style="display:flex;justify-content:space-between;color:#94a3b8;font-size:10px;margin-bottom:3px;">
        <span>Frame Buffer</span><span id="__UID__-buftxt">0</span>
      </div>
      <div id="__UID__-bufbar-bg"><div id="__UID__-bufbar"></div></div>
    </div>
    <div id="__UID__-stats"></div>
  </div>
  <div id="__UID__-wrap">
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
document.getElementById(`${UID}-title`).textContent = CFG.title;
const toggleBtn = document.getElementById(`${UID}-toggle`);
const resetBtn = document.getElementById(`${UID}-reset`);
const slidersEl = document.getElementById(`${UID}-sliders`);
const statsEl = document.getElementById(`${UID}-stats`);
const bufBarEl = document.getElementById(`${UID}-bufbar`);
const bufTxtEl = document.getElementById(`${UID}-buftxt`);

const paramValues = {};
for (const s of CFG.sliders) {
  paramValues[s.id] = s.value;
  const div = document.createElement('div');
  div.className = `${UID}-ctrl`;
  const lbl = document.createElement('label');
  const nm = document.createElement('span'); nm.textContent = s.label;
  const vl = document.createElement('span'); vl.className = 'val';
  const dec = s.step < 1 ? (s.step < 0.1 ? 2 : 1) : 0;
  vl.textContent = Number(s.value).toFixed(dec);
  lbl.appendChild(nm); lbl.appendChild(vl);
  const inp = document.createElement('input');
  inp.type = 'range'; inp.min = s.min; inp.max = s.max; inp.step = s.step; inp.value = s.value;
  inp.addEventListener('input', () => {
    paramValues[s.id] = parseFloat(inp.value);
    vl.textContent = paramValues[s.id].toFixed(dec);
    flushBuffer();
  });
  div.appendChild(lbl); div.appendChild(inp); slidersEl.appendChild(div);
}

const statEls = {};
function setStat(k, v) {
  if (!statEls[k]) {
    const sk = document.createElement('span'); sk.className = 'k'; sk.textContent = k;
    const sv = document.createElement('span'); sv.className = 'v';
    statsEl.appendChild(sk); statsEl.appendChild(sv); statEls[k] = sv;
  }
  statEls[k].textContent = v;
}
setStat('Camera FPS', '-');
setStat('Play FPS', '-');

const scene = new THREE.Scene();
scene.background = new THREE.Color('#050814');
const w0 = Math.max(wrapEl.clientWidth, 300);
const h0 = Math.max(wrapEl.clientHeight, 300);
const camera = new THREE.PerspectiveCamera(45, w0 / h0, 0.5, 500);
camera.position.set(0, 58, 72);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(w0, h0);
wrapEl.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x0f172a, 0.95));
const dir = new THREE.DirectionalLight(0xffffff, 1.15);
dir.position.set(40, 80, 30);
scene.add(dir);

const { ny, nx } = CFG.initial_packet;
const geo = new THREE.PlaneGeometry(60, 60, nx - 1, ny - 1);
geo.rotateX(-Math.PI / 2);
const colors = new Float32Array(nx * ny * 3);
geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
const mat = new THREE.MeshStandardMaterial({
  vertexColors: true, roughness: 0.35, metalness: 0.15, side: THREE.DoubleSide,
});
const mesh = new THREE.Mesh(geo, mat);
scene.add(mesh);

function b64ToBytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function applyPacket(pkt) {
  const bytes = b64ToBytes(pkt.z_b64);
  const zi = new Int16Array(bytes.buffer, bytes.byteOffset, pkt.ny * pkt.nx);
  const posAttr = geo.attributes.position;
  const colAttr = geo.attributes.color;
  const zScale = CFG.z_scale;
  for (let i = 0; i < zi.length; i++) {
    const hNorm = zi[i] / 32767.0;
    posAttr.setY(i, hNorm * zScale);
    const t = Math.max(0, Math.min(1, 0.5 + 0.5 * hNorm));
    // Cool-to-warm wave coloring
    const r = Math.max(0, Math.min(1, 1.8 * t - 0.5));
    const g = Math.max(0, Math.min(1, 1.0 - Math.abs(2.0 * t - 1.0)));
    const b = Math.max(0, Math.min(1, 1.3 - 1.8 * t));
    colAttr.setXYZ(i, r, 0.2 + 0.75 * g, b);
  }
  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  geo.computeVertexNormals();
  if (pkt.telemetry) {
    for (const [k, v] of Object.entries(pkt.telemetry)) setStat(k, String(v));
  }
}
applyPacket(CFG.initial_packet);

const ro = new ResizeObserver(() => {
  const w = Math.max(wrapEl.clientWidth, 300);
  const h = Math.max(wrapEl.clientHeight, 300);
  camera.aspect = w / h; camera.updateProjectionMatrix(); renderer.setSize(w, h);
});
ro.observe(wrapEl);

const hasColab = Boolean(window.google && google.colab && google.colab.kernel && google.colab.kernel.invokeFunction);
const frameQueue = [];
let generation = 0;
let playing = hasColab;
let fetching = false;
let emaRttMs = null;

function updateBuf() {
  bufTxtEl.textContent = `${frameQueue.length} frames` + (fetching ? ' (buffering...)' : '');
  const maxBar = Math.max(CFG.high_water + CFG.chunk_size, 30);
  bufBarEl.style.width = `${Math.min(100, (frameQueue.length / maxBar) * 100)}%`;
}
function flushBuffer() { generation++; frameQueue.length = 0; updateBuf(); if (playing) maybeFetch(); }

async function maybeFetch() {
  if (!hasColab || !playing || fetching || frameQueue.length >= CFG.high_water) return;
  const g = generation;
  const tReq = performance.now();
  fetching = true;
  updateBuf();
  try {
    const res = await google.colab.kernel.invokeFunction(
      `${CFG.callback_prefix}.chunk`,
      [Object.assign({}, paramValues), CFG.chunk_size], {}
    );
    const rttMs = performance.now() - tReq;
    emaRttMs = emaRttMs === null ? rttMs : 0.7 * emaRttMs + 0.3 * rttMs;
    if (g === generation && playing) {
      const p = res.data['application/json'];
      for (const f of p.frames) frameQueue.push(f);
    }
  } finally {
    fetching = false;
    updateBuf();
    if (playing && frameQueue.length < CFG.high_water) maybeFetch();
  }
}

toggleBtn.addEventListener('click', () => {
  if (!hasColab) return;
  playing = !playing;
  toggleBtn.textContent = playing ? 'Pause' : 'Play';
  toggleBtn.classList.toggle('paused', !playing);
  if (playing) maybeFetch();
});
resetBtn.addEventListener('click', async () => {
  if (!hasColab) return;
  generation++; frameQueue.length = 0; updateBuf();
  const res = await google.colab.kernel.invokeFunction(`${CFG.callback_prefix}.reset`, [Object.assign({}, paramValues)], {});
  applyPacket(res.data['application/json']);
  if (playing) maybeFetch();
});

let cf = 0, pf = 0, lastS = performance.now(), lastP = performance.now();
function currentPlayIntervalMs() {
  const maxFps = Math.max(CFG.playback_fps, 1);
  if (emaRttMs === null) return 1000.0 / maxFps;
  const prodFps = (CFG.chunk_size * 1000.0) / Math.max(emaRttMs, 50.0);
  const cushion = frameQueue.length < CFG.chunk_size ? 0.80 : (frameQueue.length < CFG.high_water ? 0.95 : 1.05);
  const targetFps = Math.max(2.0, Math.min(maxFps, prodFps * cushion));
  return 1000.0 / targetFps;
}
function animate(now) {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
  cf++;
  const interval = currentPlayIntervalMs();
  if (playing && frameQueue.length > 0 && now - lastP >= interval) {
    applyPacket(frameQueue.shift());
    pf++; lastP = now; updateBuf();
  }
  if (playing && frameQueue.length < CFG.high_water) {
    maybeFetch();
  }
  if (now - lastS >= 500) {
    const dt = (now - lastS) / 1000.0;
    setStat('Camera FPS', `${(cf / dt).toFixed(0)}`);
    setStat('Play FPS', `${(pf / dt).toFixed(1)}`);
    cf = 0; pf = 0; lastS = now;
  }
}
if (hasColab) maybeFetch();
requestAnimationFrame(animate);
</script>
"""


def show_buffered_surface_3d(
    step_chunk_fn: Callable[[dict, int], dict],
    reset_fn: Callable[[dict], dict],
    initial_packet: dict,
    sliders: list[dict] | None = None,
    title: str = "3D Surface Simulation",
    z_scale: float = 12.0,
    height: int = 560,
    chunk_size: int = 15,
    low_water: int = 10,
    high_water: int | None = None,
    playback_fps: int = 24,
    callback_prefix: str = "s3d",
) -> None:
    """Display a buffered Three.js 3D heightmap simulation inside Google Colab."""
    uid = re.sub(r"[^A-Za-z0-9_]", "_", callback_prefix)
    from IPython.display import HTML, JSON, display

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
        "z_scale": float(z_scale),
        "sliders": sliders or [],
        "chunk_size": int(chunk_size),
        "low_water": int(low_water),
        "high_water": int(high_water) if high_water is not None else max(int(chunk_size) * 2, 30),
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

