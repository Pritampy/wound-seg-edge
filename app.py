"""Lightweight local web UI (Upload + Live Webcam) for YOLO11n-seg wound detection.

Zero extra dependencies beyond requirements.txt (uses Python's built-in ThreadingHTTPServer).
Works on both laptop and phone browsers on the same Wi-Fi network.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from tissue_analysis import analyze_wound_tissue

DEFAULT_WEIGHT_CANDIDATES = [
    Path("models/best.onnx"),
    Path("models/best.pt"),
    Path("best.onnx"),
    Path("best.pt"),
]

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Wound Detector — YOLO11n-seg</title>
  <style>
    :root {
      --bg-light: #f4f6f9;
      --bg-dark: #0f1419;
      --card-light: #ffffff;
      --card-dark: #182028;
      --text-light: #121820;
      --text-dark: #eef2f6;
      --muted-light: #566270;
      --muted-dark: #97a3b0;
      --border-light: #d7dee6;
      --border-dark: #2c3844;
      --brand-light: #0f766e;
      --brand-dark: #2dd4bf;
      --brand-text-light: #ffffff;
      --brand-text-dark: #042f2e;
      --danger-light: #b91c1c;
      --danger-dark: #f87171;
      --scroll-track-light: #e5e9ee;
      --scroll-track-dark: #1c252e;
      --scroll-thumb-light: #6b7785;
      --scroll-thumb-dark: #8a97a6;

      --bg: var(--bg-light);
      --card: var(--card-light);
      --text: var(--text-light);
      --muted: var(--muted-light);
      --border: var(--border-light);
      --brand: var(--brand-light);
      --brand-text: var(--brand-text-light);
      --danger: var(--danger-light);
      --scroll-track: var(--scroll-track-light);
      --scroll-thumb: var(--scroll-thumb-light);

      color-scheme: light dark;
      accent-color: var(--brand);
      scrollbar-color: var(--scroll-thumb) var(--scroll-track);
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: var(--bg-dark);
        --card: var(--card-dark);
        --text: var(--text-dark);
        --muted: var(--muted-dark);
        --border: var(--border-dark);
        --brand: var(--brand-dark);
        --brand-text: var(--brand-text-dark);
        --danger: var(--danger-dark);
        --scroll-track: var(--scroll-track-dark);
        --scroll-thumb: var(--scroll-thumb-dark);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --card: light-dark(var(--card-light), var(--card-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --brand: light-dark(var(--brand-light), var(--brand-dark));
        --brand-text: light-dark(var(--brand-text-light), var(--brand-text-dark));
        --danger: light-dark(var(--danger-light), var(--danger-dark));
        --scroll-track: light-dark(var(--scroll-track-light), var(--scroll-track-dark));
        --scroll-thumb: light-dark(var(--scroll-thumb-light), var(--scroll-thumb-dark));
      }
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    main {
      max-width: 980px;
      margin: 0 auto;
      padding: 1.25rem;
      display: grid;
      gap: 1rem;
    }

    header {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.5rem;
    }

    h1 {
      margin: 0;
      font-size: 1.5rem;
    }

    .badge {
      font-size: 0.85rem;
      padding: 0.2rem 0.6rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--muted);
    }

    .badge.ok { color: var(--brand); border-color: var(--brand); }
    .badge.warn { color: var(--danger); border-color: var(--danger); }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem;
      display: grid;
      gap: 0.9rem;
    }

    .tabs {
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
    }

    button {
      font: inherit;
      padding: 0.5rem 0.95rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      cursor: pointer;
    }

    button.primary {
      background: var(--brand);
      color: var(--brand-text);
      border-color: var(--brand);
      font-weight: 600;
    }

    button[aria-selected="true"] {
      background: var(--brand);
      color: var(--brand-text);
      border-color: var(--brand);
      font-weight: 600;
    }

    button:disabled { opacity: 0.55; cursor: not-allowed; }

    .controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.75rem;
    }

    .slider-wrap {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      flex: 1 1 220px;
    }

    input[type="range"] {
      flex: 1;
      accent-color: var(--brand);
    }

    @supports not (accent-color: #0f766e) {
      input[type="range"] {
        -webkit-appearance: none;
        appearance: none;
        background: transparent;
      }
      input[type="range"]::-webkit-slider-runnable-track {
        height: 6px;
        border-radius: 4px;
        background: linear-gradient(to right, var(--brand) var(--progress, 25%), var(--border) var(--progress, 25%));
      }
      input[type="range"]::-webkit-slider-thumb {
        -webkit-appearance: none;
        appearance: none;
        height: 16px;
        width: 16px;
        border-radius: 50%;
        background: var(--brand);
        margin-top: -5px;
      }
      input[type="range"]::-moz-range-track {
        height: 6px;
        border-radius: 4px;
        background: var(--border);
      }
      input[type="range"]::-moz-range-progress {
        height: 6px;
        border-radius: 4px;
        background: var(--brand);
      }
      input[type="range"]::-moz-range-thumb {
        height: 16px;
        width: 16px;
        border: none;
        border-radius: 50%;
        background: var(--brand);
      }
    }

    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 1.5rem;
      text-align: center;
      color: var(--muted);
      cursor: pointer;
    }

    .dropzone.dragover {
      border-color: var(--brand);
      color: var(--text);
    }

    .preview-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 0.9rem;
    }

    figure {
      margin: 0;
      display: grid;
      gap: 0.35rem;
    }

    figcaption {
      font-size: 0.85rem;
      color: var(--muted);
    }

    img, video {
      width: 100%;
      max-height: 440px;
      object-fit: contain;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #00000018;
    }

    .metrics {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 0.6rem;
    }

    .metric {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.6rem 0.75rem;
    }

    .metric-label {
      font-size: 0.78rem;
      color: var(--muted);
    }

    .metric-value {
      font-size: 1.2rem;
      font-weight: 700;
    }

    .hidden { display: none !important; }
    #errorBox { color: var(--danger); font-size: 0.9rem; }

    .tissue-box {
      border-top: 1px solid var(--border);
      padding-top: 0.75rem;
      display: grid;
      gap: 0.5rem;
    }

    .tissue-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.4rem;
      font-size: 0.9rem;
    }

    .tissue-bar {
      display: flex;
      height: 12px;
      border-radius: 999px;
      overflow: hidden;
      background: var(--border);
    }

    .tissue-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
      font-size: 0.85rem;
      color: var(--muted);
    }

    .swatch {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 0.3rem;
      vertical-align: middle;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Wound Detector <span style="color: var(--muted); font-weight: 400;">YOLO11n-seg</span></h1>
      <span id="modelBadge" class="badge">Checking model…</span>
    </header>

    <section class="card">
      <div class="controls">
        <div class="tabs" role="tablist" aria-label="Input mode">
          <button id="tabUpload" role="tab" aria-selected="true" type="button">Upload Image</button>
          <button id="tabCamera" role="tab" aria-selected="false" type="button">Live Camera</button>
        </div>
        <div class="slider-wrap">
          <label for="confSlider">Confidence:</label>
          <input id="confSlider" type="range" min="5" max="95" value="25">
          <output id="confValue" for="confSlider">0.25</output>
        </div>
      </div>

      <div id="uploadPane">
        <div id="dropzone" class="dropzone" tabindex="0" role="button" aria-label="Choose or drop a wound image">
          Drop a wound image here, or click to select
          <input id="fileInput" type="file" accept="image/*" class="hidden">
        </div>
      </div>

      <div id="cameraPane" class="hidden">
        <div class="controls">
          <button id="startCamBtn" class="primary" type="button">Start Camera</button>
          <button id="stopCamBtn" type="button" disabled>Stop Camera</button>
        </div>
      </div>

      <div id="errorBox" role="alert"></div>
    </section>

    <section class="card">
      <div class="preview-grid">
        <figure>
          <figcaption>Input</figcaption>
          <img id="inputImg" alt="Uploaded wound image preview" class="hidden">
          <video id="cameraVideo" autoplay playsinline muted class="hidden"></video>
        </figure>
        <figure>
          <figcaption>Segmentation Output</figcaption>
          <img id="outputImg" alt="Wound segmentation result" class="hidden">
        </figure>
      </div>

      <div class="metrics">
        <div class="metric">
          <div class="metric-label">Wounds detected</div>
          <div id="mCount" class="metric-value">—</div>
        </div>
        <div class="metric">
          <div class="metric-label">Max confidence</div>
          <div id="mConf" class="metric-value">—</div>
        </div>
        <div class="metric">
          <div class="metric-label">Wound area</div>
          <div id="mArea" class="metric-value">—</div>
        </div>
        <div class="metric">
          <div class="metric-label">Inference time</div>
          <div id="mTime" class="metric-value">—</div>
        </div>
      </div>

      <div class="tissue-box">
        <div class="tissue-header">
          <strong>Tissue Proxy (inside wound mask)</strong>
          <span id="tSeverity" style="color: var(--muted);">—</span>
        </div>
        <div class="tissue-bar" aria-label="Tissue composition bar">
          <div id="barGran" style="width: 0%; background: #dc3c3c;"></div>
          <div id="barSlough" style="width: 0%; background: #ebc828;"></div>
          <div id="barNecro" style="width: 0%; background: #262626;"></div>
          <div id="barOther" style="width: 0%; background: #9ca3af;"></div>
        </div>
        <div class="tissue-legend">
          <span><span class="swatch" style="background: #dc3c3c;"></span>Granulation: <strong id="tGran">—</strong></span>
          <span><span class="swatch" style="background: #ebc828;"></span>Slough: <strong id="tSlough">—</strong></span>
          <span><span class="swatch" style="background: #262626;"></span>Necrosis: <strong id="tNecro">—</strong></span>
          <span><span class="swatch" style="background: #9ca3af;"></span>Other: <strong id="tOther">—</strong></span>
        </div>
        <div style="font-size: 0.78rem; color: var(--muted);">
          Heuristic color proxy (red/yellow/dark) — not a clinical depth or tissue diagnosis.
        </div>
      </div>
    </section>
  </main>

  <canvas id="captureCanvas" class="hidden"></canvas>

  <script>
    const modelBadge = document.getElementById('modelBadge');
    const tabUpload = document.getElementById('tabUpload');
    const tabCamera = document.getElementById('tabCamera');
    const uploadPane = document.getElementById('uploadPane');
    const cameraPane = document.getElementById('cameraPane');
    const confSlider = document.getElementById('confSlider');
    const confValue = document.getElementById('confValue');
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const startCamBtn = document.getElementById('startCamBtn');
    const stopCamBtn = document.getElementById('stopCamBtn');
    const inputImg = document.getElementById('inputImg');
    const cameraVideo = document.getElementById('cameraVideo');
    const outputImg = document.getElementById('outputImg');
    const captureCanvas = document.getElementById('captureCanvas');
    const errorBox = document.getElementById('errorBox');
    const mCount = document.getElementById('mCount');
    const mConf = document.getElementById('mConf');
    const mArea = document.getElementById('mArea');
    const mTime = document.getElementById('mTime');
    const tSeverity = document.getElementById('tSeverity');
    const tGran = document.getElementById('tGran');
    const tSlough = document.getElementById('tSlough');
    const tNecro = document.getElementById('tNecro');
    const tOther = document.getElementById('tOther');
    const barGran = document.getElementById('barGran');
    const barSlough = document.getElementById('barSlough');
    const barNecro = document.getElementById('barNecro');
    const barOther = document.getElementById('barOther');

    let stream = null;
    let camTimer = null;
    let inFlight = false;
    let lastDataUrl = null;

    function setError(msg) {
      errorBox.textContent = msg || '';
    }

    function syncSliderProgress() {
      const val = Number(confSlider.value);
      confValue.textContent = (val / 100).toFixed(2);
      if (!CSS.supports('accent-color', 'auto')) {
        const pct = ((val - Number(confSlider.min)) / (Number(confSlider.max) - Number(confSlider.min))) * 100;
        confSlider.style.setProperty('--progress', `${pct}%`);
      }
    }

    confSlider.addEventListener('input', () => {
      syncSliderProgress();
      if (lastDataUrl && !stream) predict(lastDataUrl);
    });
    syncSliderProgress();

    async function checkHealth() {
      try {
        const res = await fetch('/api/health');
        const data = await res.json();
        if (data.loaded) {
          modelBadge.textContent = `Model: ${data.model}`;
          modelBadge.className = 'badge ok';
        } else {
          modelBadge.textContent = 'No trained weights found';
          modelBadge.className = 'badge warn';
          setError(data.message || 'Place best.onnx or best.pt into runs/wound_seg/yolo11n/weights/ and restart.');
        }
      } catch (err) {
        modelBadge.textContent = 'Server unreachable';
        modelBadge.className = 'badge warn';
      }
    }

    async function predict(dataUrl) {
      if (inFlight) return;
      inFlight = true;
      setError('');
      try {
        const res = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image: dataUrl,
            conf: Number(confSlider.value) / 100,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          setError(data.error || 'Prediction failed');
          return;
        }
        outputImg.src = data.image;
        outputImg.classList.remove('hidden');
        mCount.textContent = data.count;
        mConf.textContent = data.count > 0 ? `${(data.max_conf * 100).toFixed(1)}%` : '—';
        mArea.textContent = `${data.area_pct.toFixed(1)}%`;
        mTime.textContent = `${data.latency_ms.toFixed(0)} ms`;
        if (data.tissue) {
          const t = data.tissue;
          tSeverity.textContent = t.severity;
          tGran.textContent = `${t.granulation_pct.toFixed(1)}%`;
          tSlough.textContent = `${t.slough_pct.toFixed(1)}%`;
          tNecro.textContent = `${t.necrosis_pct.toFixed(1)}%`;
          tOther.textContent = `${t.other_pct.toFixed(1)}%`;
          barGran.style.width = `${t.granulation_pct}%`;
          barSlough.style.width = `${t.slough_pct}%`;
          barNecro.style.width = `${t.necrosis_pct}%`;
          barOther.style.width = `${t.other_pct}%`;
        }
      } catch (err) {
        setError(`Request error: ${err.message}`);
      } finally {
        inFlight = false;
      }
    }

    function handleFile(file) {
      if (!file || !file.type.startsWith('image/')) return;
      stopCamera();
      const reader = new FileReader();
      reader.onload = () => {
        lastDataUrl = reader.result;
        inputImg.src = lastDataUrl;
        inputImg.classList.remove('hidden');
        cameraVideo.classList.add('hidden');
        predict(lastDataUrl);
      };
      reader.readAsDataURL(file);
    }

    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') fileInput.click();
    });
    fileInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
    dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      handleFile(e.dataTransfer.files[0]);
    });

    function setTab(mode) {
      const isUpload = mode === 'upload';
      tabUpload.setAttribute('aria-selected', String(isUpload));
      tabCamera.setAttribute('aria-selected', String(!isUpload));
      uploadPane.classList.toggle('hidden', !isUpload);
      cameraPane.classList.toggle('hidden', isUpload);
      if (isUpload) stopCamera();
    }

    tabUpload.addEventListener('click', () => setTab('upload'));
    tabCamera.addEventListener('click', () => setTab('camera'));

    async function startCamera() {
      setError('');
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment' },
          audio: false,
        });
        cameraVideo.srcObject = stream;
        cameraVideo.classList.remove('hidden');
        inputImg.classList.add('hidden');
        startCamBtn.disabled = true;
        stopCamBtn.disabled = false;

        camTimer = setInterval(() => {
          if (!cameraVideo.videoWidth || inFlight) return;
          captureCanvas.width = cameraVideo.videoWidth;
          captureCanvas.height = cameraVideo.videoHeight;
          const ctx = captureCanvas.getContext('2d');
          ctx.drawImage(cameraVideo, 0, 0);
          predict(captureCanvas.toDataURL('image/jpeg', 0.8));
        }, 450);
      } catch (err) {
        setError(`Camera access failed: ${err.message}`);
      }
    }

    function stopCamera() {
      if (camTimer) {
        clearInterval(camTimer);
        camTimer = null;
      }
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      cameraVideo.srcObject = null;
      startCamBtn.disabled = false;
      stopCamBtn.disabled = true;
    }

    startCamBtn.addEventListener('click', startCamera);
    stopCamBtn.addEventListener('click', stopCamera);

    checkHealth();
  </script>
</body>
</html>
"""


class ModelState:
    def __init__(self, weights_path: Path | None) -> None:
        self.weights_path = weights_path
        self.model: YOLO | None = None
        self.lock = threading.Lock()
        if weights_path is not None and weights_path.exists():
            self.model = YOLO(str(weights_path))
            print(f"Loaded model: {weights_path}")
        else:
            print(
                "No trained weights found yet. "
                "Drop best.onnx or best.pt into runs/wound_seg/yolo11n/weights/ and restart."
            )

    def predict(self, image_bgr: np.ndarray, conf: float) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError(
                "No trained model loaded. Place best.onnx or best.pt in "
                "runs/wound_seg/yolo11n/weights/ or pass --weights."
            )

        t0 = time.perf_counter()
        with self.lock:
            results = self.model.predict(image_bgr, conf=conf, imgsz=640, verbose=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = results[0]
        count = len(result.boxes) if result.boxes is not None else 0
        max_conf = float(result.boxes.conf.max().item()) if count > 0 else 0.0

        area_pct = 0.0
        tissue_info = {
            "granulation_pct": 0.0,
            "slough_pct": 0.0,
            "necrosis_pct": 0.0,
            "other_pct": 0.0,
            "severity": "No wound detected",
        }

        if result.masks is not None and result.masks.data is not None and len(result.masks.data) > 0:
            raw_union = result.masks.data.cpu().numpy().any(axis=0).astype(np.uint8)
            h, w = image_bgr.shape[:2]
            union_mask = cv2.resize(raw_union, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            area_pct = float(union_mask.mean() * 100.0)
            tissue_res = analyze_wound_tissue(image_bgr, union_mask)
            annotated = tissue_res.pop("overlay_bgr")
            tissue_info = tissue_res
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf_val = float(box.conf[0].item())
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (110, 185, 15), 2)
                    cv2.putText(
                        annotated,
                        f"wound {conf_val:.2f}",
                        (x1, max(y1 - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (110, 185, 15),
                        2,
                    )
        else:
            annotated = result.plot()

        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        return {
            "image": f"data:image/jpeg;base64,{b64}",
            "count": count,
            "max_conf": max_conf,
            "area_pct": area_pct,
            "latency_ms": latency_ms,
            "tissue": tissue_info,
        }


def find_weights(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    for candidate in DEFAULT_WEIGHT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def decode_data_url(data_url: str) -> np.ndarray:
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image data.")
    return img


def make_handler(state: ModelState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/health":
                self._send_json(
                    200,
                    {
                        "loaded": state.model is not None,
                        "model": str(state.weights_path) if state.model is not None else None,
                        "message": None
                        if state.model is not None
                        else "Place best.onnx or best.pt in runs/wound_seg/yolo11n/weights/ and restart.",
                    },
                )
                return

            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self.send_error(404)
                return

            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                img = decode_data_url(body["image"])
                conf = float(body.get("conf", 0.25))
                conf = min(max(conf, 0.05), 0.95)
                result = state.predict(img, conf)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start local web UI for wound segmentation.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to best.onnx or best.pt.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (0.0.0.0 allows phone on LAN).")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on.")
    args = parser.parse_args()

    state = ModelState(find_weights(args.weights))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Wound Detector UI running at http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
