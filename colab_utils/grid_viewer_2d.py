"""Buffered HTML5 Canvas 2D heatmap viewer & interactive obstacle brush for Colab."""

from __future__ import annotations

import base64
import json
import re
from typing import Callable

import numpy as np


def pack_grid_2d(
    grid_2d: np.ndarray,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> dict:
    """Quantize a 2D scalar field (ny, nx) into uint8 base64 payload."""
    arr = np.asarray(grid_2d, dtype=np.float32)
    ny, nx = arr.shape
    span = max(float(vmax) - float(vmin), 1e-8)
    u8 = np.clip(np.rint((arr - float(vmin)) * (255.0 / span)), 0, 255).astype(np.uint8)
    return {
        "ny": int(ny),
        "nx": int(nx),
        "val_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
    }


_VIEWER_TEMPLATE = r"""
<style>
  #__UID__-root {
    display: flex; flex-direction: row; gap: 12px; background: #0b0f19; color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 12px; border-radius: 10px; border: 1px solid #1e293b; max-width: 100%;
  }
  #__UID__-panel {
    width: 240px; flex-shrink: 0; display: flex; flex-direction: column; gap: 10px;
    background: #111827; padding: 12px; border-radius: 8px; border: 1px solid #1f2937; font-size: 12px;
  }
  #__UID__-panel h3 { margin: 0 0 2px 0; font-size: 14px; color: #f8fafc; }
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
  .__UID__-ctrl span.val { color: #38bdf8; font-weight: 600; }
  .__UID__-ctrl input[type="range"] { width: 100%; accent-color: #38bdf8; margin: 0; }
  #__UID__-canvas-wrap {
    flex: 1; display: flex; align-items: center; justify-content: center;
    background: #050814; border-radius: 8px; border: 1px solid #1f2937; padding: 8px;
  }
  #__UID__-canvas {
    width: 100%; max-height: 540px; image-rendering: pixelated; border-radius: 4px;
  }
  #__UID__-bufbar-bg { height: 6px; border-radius: 3px; background: #1e293b; overflow: hidden; }
  #__UID__-bufbar { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #22c55e); }
</style>

<div id="__UID__-root">
  <div id="__UID__-panel">
    <h3 id="__UID__-title"></h3>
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
    <div id="__UID__-info" style="color:#94a3b8;font-size:11px;"></div>
  </div>
  <div id="__UID__-canvas-wrap">
    <canvas id="__UID__-canvas"></canvas>
  </div>
</div>

<script>
(() => {
  const CFG = __CONFIG_JSON__;
  const UID = CFG.uid;
  document.getElementById(`${UID}-title`).textContent = CFG.title;
  const canvas = document.getElementById(`${UID}-canvas`);
  const ctx = canvas.getContext('2d');
  const toggleBtn = document.getElementById(`${UID}-toggle`);
  const resetBtn = document.getElementById(`${UID}-reset`);
  const slidersEl = document.getElementById(`${UID}-sliders`);
  const bufBarEl = document.getElementById(`${UID}-bufbar`);
  const bufTxtEl = document.getElementById(`${UID}-buftxt`);
  const infoEl = document.getElementById(`${UID}-info`);

  const CMAPS = {
    plasma: [[0,13,8,135],[0.25,106,0,168],[0.5,177,42,144],[0.75,225,100,98],[1,240,249,33]],
    viridis: [[0,68,1,84],[0.25,59,82,139],[0.5,33,145,140],[0.75,94,201,98],[1,253,231,37]],
    inferno: [[0,0,0,4],[0.25,87,16,110],[0.5,188,55,84],[0.75,249,142,9],[1,252,255,164]],
    rdbu: [[0,33,102,172],[0.25,103,169,207],[0.5,247,247,247],[0.75,239,138,98],[1,178,24,43]],
    gray: [[0,0,0,0],[1,255,255,255]],
  };
  const stops = CMAPS[CFG.colormap] || CMAPS.plasma;
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let a = stops[0], b = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) { a = stops[k]; b = stops[k + 1]; break; }
    }
    const f = (t - a[0]) / Math.max(b[0] - a[0], 1e-6);
    lut[i * 3] = Math.round(a[1] + (b[1] - a[1]) * f);
    lut[i * 3 + 1] = Math.round(a[2] + (b[2] - a[2]) * f);
    lut[i * 3 + 2] = Math.round(a[3] + (b[3] - a[3]) * f);
  }

  const paramValues = {};
  for (const s of CFG.sliders) {
    paramValues[s.id] = s.value;
    const div = document.createElement('div'); div.className = `${UID}-ctrl`;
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
      generation++; frameQueue.length = 0; updateBuf(); if (playing) maybeFetch();
    });
    div.appendChild(lbl); div.appendChild(inp); slidersEl.appendChild(div);
  }

  function b64ToBytes(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  let imgData = null;
  function drawFrame(pkt) {
    if (canvas.width !== pkt.nx || canvas.height !== pkt.ny) {
      canvas.width = pkt.nx; canvas.height = pkt.ny;
      imgData = ctx.createImageData(pkt.nx, pkt.ny);
    }
    const vals = b64ToBytes(pkt.val_b64);
    const d = imgData.data;
    for (let i = 0; i < vals.length; i++) {
      const c = vals[i] * 3;
      const p = i * 4;
      d[p] = lut[c]; d[p + 1] = lut[c + 1]; d[p + 2] = lut[c + 2]; d[p + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    if (pkt.info) infoEl.textContent = pkt.info;
  }
  drawFrame(CFG.initial_packet);

  const hasColab = Boolean(window.google && google.colab && google.colab.kernel && google.colab.kernel.invokeFunction);
  const frameQueue = [];
  let generation = 0, playing = hasColab, fetching = false, emaRttMs = null;
  function updateBuf() {
    bufTxtEl.textContent = `${frameQueue.length} frames` + (fetching ? ' (buffering...)' : '');
    const maxBar = Math.max(CFG.high_water + CFG.chunk_size, 36);
    bufBarEl.style.width = `${Math.min(100, (frameQueue.length / maxBar) * 100)}%`;
  }
  async function maybeFetch() {
    if (!hasColab || !playing || fetching || frameQueue.length >= CFG.high_water) return;
    const g = generation;
    const tReq = performance.now();
    fetching = true;
    updateBuf();
    try {
      const res = await google.colab.kernel.invokeFunction(
        `${CFG.callback_prefix}.chunk`, [Object.assign({}, paramValues), CFG.chunk_size], {}
      );
      const rttMs = performance.now() - tReq;
      emaRttMs = emaRttMs === null ? rttMs : 0.7 * emaRttMs + 0.3 * rttMs;
      if (g === generation && playing) {
        for (const f of res.data['application/json'].frames) frameQueue.push(f);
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
    drawFrame(res.data['application/json']);
    if (playing) maybeFetch();
  });
  let lastP = performance.now();
  function currentPlayIntervalMs() {
    const maxFps = Math.max(CFG.playback_fps, 1);
    if (emaRttMs === null) return 1000.0 / maxFps;
    const prodFps = (CFG.chunk_size * 1000.0) / Math.max(emaRttMs, 50.0);
    const cushion = frameQueue.length < CFG.chunk_size ? 0.80 : (frameQueue.length < CFG.high_water ? 0.95 : 1.05);
    const targetFps = Math.max(2.0, Math.min(maxFps, prodFps * cushion));
    return 1000.0 / targetFps;
  }
  function loop(now) {
    requestAnimationFrame(loop);
    const interval = currentPlayIntervalMs();
    if (playing && frameQueue.length > 0 && now - lastP >= interval) {
      drawFrame(frameQueue.shift()); lastP = now; updateBuf();
    }
    if (playing && frameQueue.length < CFG.high_water) {
      maybeFetch();
    }
  }
  if (hasColab) maybeFetch();
  requestAnimationFrame(loop);
})();
</script>
"""


def show_buffered_grid_2d(
    step_chunk_fn: Callable[[dict, int], dict],
    reset_fn: Callable[[dict], dict],
    initial_packet: dict,
    sliders: list[dict] | None = None,
    title: str = "2D Field Simulation",
    colormap: str = "plasma",
    chunk_size: int = 20,
    low_water: int = 12,
    high_water: int | None = None,
    playback_fps: int = 28,
    callback_prefix: str = "g2d",
) -> None:
    """Display a buffered HTML5 Canvas 2D heatmap simulation inside Google Colab."""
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
        "colormap": colormap,
        "sliders": sliders or [],
        "chunk_size": int(chunk_size),
        "low_water": int(low_water),
        "high_water": int(high_water) if high_water is not None else max(int(chunk_size) * 2, 36),
        "playback_fps": int(playback_fps),
        "callback_prefix": callback_prefix,
        "initial_packet": initial_packet,
    }
    html = _VIEWER_TEMPLATE.replace("__UID__", uid).replace("__CONFIG_JSON__", json.dumps(cfg))
    display(HTML(html))


_DRAW_TEMPLATE = r"""
<div style="background:#0b0f19;padding:12px;border-radius:10px;border:1px solid #1e293b;color:#e2e8f0;font-family:sans-serif;display:inline-block;">
  <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;flex-wrap:wrap;">
    <strong style="font-size:13px;">Draw Obstacle Mask</strong>
    <button id="__UID__-draw" style="padding:4px 10px;border:none;border-radius:5px;background:#0284c7;color:#fff;cursor:pointer;">Draw</button>
    <button id="__UID__-erase" style="padding:4px 10px;border:none;border-radius:5px;background:#334155;color:#fff;cursor:pointer;">Erase</button>
    <button id="__UID__-cyl" style="padding:4px 10px;border:none;border-radius:5px;background:#334155;color:#fff;cursor:pointer;">Cylinder</button>
    <button id="__UID__-foil" style="padding:4px 10px;border:none;border-radius:5px;background:#334155;color:#fff;cursor:pointer;">Airfoil</button>
    <button id="__UID__-clear" style="padding:4px 10px;border:none;border-radius:5px;background:#7f1d1d;color:#fff;cursor:pointer;">Clear</button>
    <label style="font-size:12px;">Brush <input id="__UID__-brush" type="range" min="1" max="10" value="4"></label>
    <button id="__UID__-apply" style="padding:4px 12px;border:none;border-radius:5px;background:#16a34a;color:#fff;font-weight:600;cursor:pointer;">Apply to Python</button>
  </div>
  <canvas id="__UID__-c" style="border:1px solid #334155;border-radius:4px;cursor:crosshair;touch-action:none;"></canvas>
  <div id="__UID__-msg" style="font-size:11px;color:#94a3b8;margin-top:6px;">Drag on canvas to paint solid obstacles, then click Apply to Python.</div>
</div>
<script>
(() => {
  const NX = __NX__, NY = __NY__, SCALE = __SCALE__, CB = "__CB__";
  const c = document.getElementById("__UID__-c");
  c.width = NX * SCALE; c.height = NY * SCALE;
  const ctx = c.getContext('2d');
  const mask = new Uint8Array(NX * NY);
  let mode = 1, down = false;
  function render() {
    ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = '#38bdf8';
    for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) {
      if (mask[y * NX + x]) ctx.fillRect(x * SCALE, y * SCALE, SCALE, SCALE);
    }
  }
  function paint(ev) {
    const r = c.getBoundingClientRect();
    const cx = Math.floor((ev.clientX - r.left) / r.width * NX);
    const cy = Math.floor((ev.clientY - r.top) / r.height * NY);
    const br = parseInt(document.getElementById("__UID__-brush").value, 10);
    for (let dy = -br; dy <= br; dy++) for (let dx = -br; dx <= br; dx++) {
      if (dx * dx + dy * dy <= br * br) {
        const x = cx + dx, y = cy + dy;
        if (x >= 0 && x < NX && y >= 0 && y < NY) mask[y * NX + x] = mode;
      }
    }
    render();
  }
  c.addEventListener('pointerdown', e => { down = true; paint(e); });
  window.addEventListener('pointerup', () => { down = false; });
  c.addEventListener('pointermove', e => { if (down) paint(e); });
  document.getElementById("__UID__-draw").onclick = () => { mode = 1; };
  document.getElementById("__UID__-erase").onclick = () => { mode = 0; };
  document.getElementById("__UID__-clear").onclick = () => { mask.fill(0); render(); };
  document.getElementById("__UID__-cyl").onclick = () => {
    mask.fill(0); const cx = Math.floor(NX * 0.25), cy = Math.floor(NY * 0.5), rad = Math.floor(NY * 0.14);
    for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 <= rad * rad) mask[y * NX + x] = 1;
    render();
  };
  document.getElementById("__UID__-foil").onclick = () => {
    mask.fill(0); const x0 = Math.floor(NX * 0.2), cy = Math.floor(NY * 0.5), chord = Math.floor(NX * 0.25);
    for (let x = x0; x < x0 + chord; x++) {
      const t = (x - x0) / chord;
      const half = Math.max(1, Math.floor(NY * 0.12 * (1.4 * Math.sqrt(t) - 0.6 * t - 0.8 * t * t)));
      for (let y = cy - half; y <= cy + half; y++) if (y >= 0 && y < NY) mask[y * NX + x] = 1;
    }
    render();
  };
  document.getElementById("__UID__-apply").onclick = async () => {
    let bin = ''; for (let i = 0; i < mask.length; i++) bin += String.fromCharCode(mask[i]);
    const b64 = btoa(bin);
    if (window.google && google.colab && google.colab.kernel) {
      await google.colab.kernel.invokeFunction(CB, [b64, NX, NY], {});
      document.getElementById("__UID__-msg").textContent = 'Obstacle mask sent to Python!';
    } else {
      document.getElementById("__UID__-msg").textContent = 'Requires Google Colab to send mask to Python.';
    }
  };
  document.getElementById("__UID__-cyl").onclick();
})();
</script>
"""


def draw_obstacle_mask(
    on_mask_fn: Callable[[np.ndarray], None],
    nx: int = 160,
    ny: int = 64,
    scale: int = 4,
    callback_name: str = "lbm.set_mask",
) -> None:
    """Display an interactive HTML5 Canvas brush to draw arbitrary 2D obstacle masks."""
    uid = re.sub(r"[^A-Za-z0-9_]", "_", callback_name)
    from IPython.display import HTML, JSON, display

    def _cb(b64: str, w: int, h: int):
        raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        mask = raw.reshape((int(h), int(w))).astype(bool)
        on_mask_fn(mask)
        return JSON({"ok": True, "solid_cells": int(mask.sum())})

    try:
        from google.colab import output as colab_output  # type: ignore

        colab_output.register_callback(callback_name, _cb)
    except ImportError:
        pass

    html = (
        _DRAW_TEMPLATE.replace("__UID__", uid)
        .replace("__NX__", str(int(nx)))
        .replace("__NY__", str(int(ny)))
        .replace("__SCALE__", str(int(scale)))
        .replace("__CB__", callback_name)
    )
    display(HTML(html))

