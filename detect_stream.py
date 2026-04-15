from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from http import server
from urllib import request
from urllib.parse import urlparse
import cv2
import numpy as np
from ultralytics import YOLO

STREAM_URL_IWKOWA = "https://streaming.km-net.pl/hls/Iwkowa/"
STREAM_URL_ZAKLICZYN = "https://streaming.km-net.pl/hls/zakliczyn_rynek/"

STREAM_URL_KRAKOW = "https://hoktastream1.webcamera.pl/krakow_cam_9a3b91/krakow_cam_9a3b91.stream/playlist.m3u8"
STREAM_SOURCES = [
    ("IWKOWA", STREAM_URL_IWKOWA),
    ("ZAKLICZYN", STREAM_URL_ZAKLICZYN),
    ("KRAKOW", STREAM_URL_KRAKOW),
]

SHOW_WINDOW = False
ENABLE_WEB_PREVIEW = True
WEB_PREVIEW_HOST = "127.0.0.1"
WEB_PREVIEW_PORT = 8765
MODEL_CONF = 0.1
MODEL_IMGSZ = 480
MODEL_WEIGHTS = "yolov8s.pt"
PROCESS_EVERY_NTH_FRAME = 2
PREVIEW_MAX_FPS = 20
PREVIEW_MAX_WIDTH = 1280
JPEG_QUALITY = 72
CAPTURE_WIDTH = 1280
STREAM_FPS = 12

_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:147.0) Gecko/20100101 Firefox/147.0"

def _origin_for(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"

def _request_headers_for(url: str) -> dict[str, str]:
    origin = _origin_for(url)
    return {
        "Accept": "*/*",
        "Origin": origin,
        "Referer": origin + "/",
        "Host": urlparse(url).netloc,
        "User-Agent": _USER_AGENT,
    }

def _ffmpeg_headers_for(url: str) -> str:
    origin = _origin_for(url)
    return (
        f"User-Agent: {_USER_AGENT}\r\n"
        f"Accept: */*\r\n"
        f"Origin: {origin}\r\n"
        f"Referer: {origin}/\r\n"
    )

def _probe_dimensions(url: str) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-headers", _ffmpeg_headers_for(url),
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0",
        url,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        parts = r.stdout.strip().split(",")
        if len(parts) >= 2:
            return int(parts[0]), int(parts[1])
    except Exception:
        pass
    return 1280, 720

def _start_ffmpeg_pipe(url: str, width: int, height: int) -> subprocess.Popen:
    """Uruchamia FFmpeg jako proces z rawvideo na stdout."""
    cmd = [
        "ffmpeg",
        "-loglevel", "warning",
        "-headers", _ffmpeg_headers_for(url),
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "2",
        "-live_start_index", "-1",
        "-i", url,
        "-an",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-vf", f"scale={width}:{height}",
        "-",
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )

def _is_m3u8(url: str) -> bool:
    req = request.Request(url, headers=_request_headers_for(url), method="GET")
    with request.urlopen(req, timeout=5) as resp:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        head = resp.read(256).decode("utf-8", errors="ignore")
    return "mpegurl" in content_type or "#extm3u" in head.lower()


def _fetch_text(url: str) -> str:
    req = request.Request(url, headers=_request_headers_for(url), method="GET")
    with request.urlopen(req, timeout=5) as resp:
        return resp.read(32_768).decode("utf-8", errors="ignore")


def resolve_live_url(url: str) -> str:
    if url.endswith(".m3u8"):
        return url

    if url.endswith(".ts"):
        base = url.rsplit("/", 1)[0]
    else:
        base = url.rstrip("/")

    parent = base.rsplit("/", 1)[0] if "/" in base else base
    candidates = [
        f"{base}/index.m3u8",
        f"{base}/playlist.m3u8",
        f"{base}/prog_index.m3u8",
        f"{base}/chunklist.m3u8",
        f"{base}/live.m3u8",
        f"{base}/master.m3u8",
        f"{parent}/index.m3u8",
        f"{parent}/playlist.m3u8",
        f"{parent}/prog_index.m3u8",
        f"{parent}/chunklist.m3u8",
        f"{parent}/live.m3u8",
        f"{parent}/master.m3u8",
    ]

    for candidate in candidates:
        try:
            if _is_m3u8(candidate):
                print(f"[INFO] Używam playlisty live: {candidate}")
                return candidate
        except Exception:
            continue

    for page_url in (f"{base}/", f"{parent}/"):
        try:
            html = _fetch_text(page_url)
            matches = re.findall(r"https?://[^\"'\s>]+\.m3u8", html, flags=re.IGNORECASE)
            if not matches:
                rel = re.findall(r"[\w\-./]+\.m3u8", html, flags=re.IGNORECASE)
                matches = [m for m in rel if not m.lower().startswith("javascript:")]

            for m in matches:
                candidate = m if m.startswith("http") else f"{base}/{m.lstrip('/')}"
                try:
                    if _is_m3u8(candidate):
                        print(f"[INFO] Znaleziono m3u8 w HTML: {candidate}")
                        return candidate
                except Exception:
                    continue
        except Exception:
            continue

    print("[WARN] Nie znaleziono playlisty m3u8, zostaje URL wejściowy.")
    return url

class PreviewState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.running = True

    def update(self, frame) -> None:
        h, w = frame.shape[:2]
        if w > PREVIEW_MAX_WIDTH:
            new_h = int(h * (PREVIEW_MAX_WIDTH / w))
            frame = cv2.resize(frame, (PREVIEW_MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return
        with self.lock:
            self.latest_jpeg = buf.tobytes()


class FrameState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_seq = 0
        self.running = True

    def publish(self, frame) -> None:
        with self.lock:
            self.latest_frame = frame
            self.latest_seq += 1

    def read(self):
        with self.lock:
            if self.latest_frame is None:
                return None, 0
            return self.latest_frame.copy(), self.latest_seq


class InferenceState:
    """Przechowuje najnowszą annotated klatkę gotową do podglądu."""
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_annotated = None
        self.detections = 0
        self.person_count = 0
        self.running = True

    def publish(self, frame, detections: int, person_count: int = 0) -> None:
        with self.lock:
            self.latest_annotated = frame
            self.detections = detections
            self.person_count = person_count

    def read(self):
        with self.lock:
            return self.latest_annotated, self.detections

    def read_persons(self) -> int:
        with self.lock:
            return self.person_count


class PersonCounter:
    """Zlicza osoby i uśrednia w interwałach (domyślnie 30s).

    Przechowuje historię uśrednionych wartości (FIFO, max_history punktów).
    Thread-safe.
    """

    INTERVAL_SECONDS = 30
    MAX_HISTORY = 240  # ~2 godziny przy 30s interwale

    def __init__(self, source_name: str) -> None:
        self.source_name = source_name
        self.lock = threading.Lock()
        self._current_counts: list[int] = []
        self._interval_start = time.time()
        self._history: collections.deque[dict] = collections.deque(maxlen=self.MAX_HISTORY)
        self._latest_person_count = 0

    def record(self, person_count: int) -> None:
        """Rejestruje liczbę osób z bieżącej klatki."""
        now = time.time()
        with self.lock:
            self._latest_person_count = person_count
            self._current_counts.append(person_count)
            if now - self._interval_start >= self.INTERVAL_SECONDS:
                self._flush_interval(now)

    def _flush_interval(self, now: float) -> None:
        """Zamyka bieżący interwał i dodaje do historii (wywoływane z lockiem)."""
        counts = self._current_counts
        if not counts:
            return
        avg_val = sum(counts) / len(counts)
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "avg_persons": round(avg_val, 2),
            "max_persons": max(counts),
            "min_persons": min(counts),
            "samples": len(counts),
        }
        self._history.append(entry)
        self._current_counts = []
        self._interval_start = now

    def get_current_avg(self) -> float:
        with self.lock:
            if not self._current_counts:
                return 0.0
            return round(sum(self._current_counts) / len(self._current_counts), 2)

    def get_current_count(self) -> int:
        with self.lock:
            return self._latest_person_count

    def get_history(self) -> list[dict]:
        with self.lock:
            return list(self._history)

    def get_stats(self) -> dict:
        with self.lock:
            return {
                "current_persons": self._latest_person_count,
                "current_avg": round(
                    sum(self._current_counts) / len(self._current_counts), 2
                ) if self._current_counts else 0.0,
                "current_samples": len(self._current_counts),
                "interval_seconds": self.INTERVAL_SECONDS,
                "history": list(self._history),
            }


def inference_worker(
    source_name: str,
    frame_state: FrameState,
    inf_state: InferenceState,
    model,
    model_lock: threading.Lock,
    device: str,
    use_half: bool,
    target_classes: list[int],
    person_counter: PersonCounter | None = None,
) -> None:
    last_seq = 0
    frame_id = 0
    t0 = time.perf_counter()
    try:
        while inf_state.running:
            frame, seq = frame_state.read()
            if frame is None or seq == last_seq:
                time.sleep(0.005)
                continue
            last_seq = seq
            frame_id += 1

            if PROCESS_EVERY_NTH_FRAME > 1 and (frame_id % PROCESS_EVERY_NTH_FRAME) != 0:
                continue

            with model_lock:
                results = model.predict(
                    source=frame,
                    conf=MODEL_CONF,
                    classes=target_classes,
                    imgsz=MODEL_IMGSZ,
                    device=device,
                    half=use_half,
                    verbose=False,
                )
            annotated = results[0].plot()
            boxes = results[0].boxes
            count = 0 if boxes is None else len(boxes)

            # Count persons specifically (class 0)
            person_count = 0
            if boxes is not None and len(boxes) > 0:
                classes = boxes.cls.cpu().numpy()
                person_count = int((classes == 0).sum())

            inf_state.publish(annotated, count, person_count)

            if person_counter is not None:
                person_counter.record(person_count)

            if frame_id % 20 == 0:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[YOLO][{source_name}] frame={frame_id} det={count}"
                    f" persons={person_count} yolo_fps={frame_id/dt:.1f}"
                )
    except Exception as e:
        print(f"[ERR] inference_worker[{source_name}]: {e}")


def capture_worker(source_name: str, frame_state: FrameState, source_root_url: str) -> None:
    """FFmpeg pipe: brak freeze na granicach segmentów HLS."""
    live_url = resolve_live_url(source_root_url)

    print(f"[INFO][{source_name}] Probing wymiarów...")
    src_w, src_h = _probe_dimensions(live_url)
    cap_h = max(2, int(src_h * CAPTURE_WIDTH / src_w) & ~1)
    cap_w = CAPTURE_WIDTH
    frame_size = cap_w * cap_h * 3
    print(f"[INFO][{source_name}] Wymiary pipe: {cap_w}x{cap_h} (oryg {src_w}x{src_h})")

    while frame_state.running:
        proc = None
        try:
            proc = _start_ffmpeg_pipe(live_url, cap_w, cap_h)
            print(f"[INFO][{source_name}] FFmpeg pipe uruchomiony.")
            frame_interval = 1.0 / STREAM_FPS
            next_frame_ts = time.perf_counter()
            while frame_state.running:
                raw = bytearray()
                while len(raw) < frame_size:
                    chunk = proc.stdout.read(frame_size - len(raw))
                    if not chunk:
                        break
                    raw += chunk
                if len(raw) < frame_size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((cap_h, cap_w, 3)).copy()
                frame_state.publish(frame)
                next_frame_ts += frame_interval
                sleep_t = next_frame_ts - time.perf_counter()
                if sleep_t > 0:
                    time.sleep(sleep_t)
                else:
                    next_frame_ts = time.perf_counter()
        except Exception as e:
            print(f"[WARN] capture_worker[{source_name}]: {e}")
        finally:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass

        if frame_state.running:
            print(f"[WARN][{source_name}] Capture reconnect...")
            time.sleep(0.5)
            live_url = resolve_live_url(source_root_url)


def _make_placeholder_frame(label: str, width: int = 1280, height: int = 720) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        img,
        f"Oczekiwanie na stream: {label}",
        (20, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return img


def _make_placeholder_jpeg() -> bytes:
    img = _make_placeholder_frame("brak klatki")
    _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    return buf.tobytes()


def compose_two_panel(
    left_frame,
    right_frame,
    left_name: str,
    right_name: str,
) -> np.ndarray:
    left = left_frame if left_frame is not None else _make_placeholder_frame(left_name)
    right = right_frame if right_frame is not None else _make_placeholder_frame(right_name)

    h = min(left.shape[0], right.shape[0])
    if left.shape[0] != h:
        left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h), interpolation=cv2.INTER_AREA)
    if right.shape[0] != h:
        right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h), interpolation=cv2.INTER_AREA)

    panel = np.hstack([left, right])
    cv2.putText(panel, left_name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(panel, right_name, (left.shape[1] + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return panel


def _build_dashboard_html(host: str, port: int) -> str:
    """Generuje HTML dashboardu z Chart.js."""
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>YOLO Person Counter Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  *{{margin:0;padding:0;box-sizing:border-box}}
  body{{
    font-family:'Inter',system-ui,sans-serif;
    background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);
    color:#e0e0e0;
    min-height:100vh;
  }}
  .header{{
    padding:20px 32px;
    background:rgba(255,255,255,0.03);
    border-bottom:1px solid rgba(255,255,255,0.06);
    backdrop-filter:blur(20px);
    display:flex;align-items:center;gap:16px;
  }}
  .header h1{{
    font-size:1.4rem;font-weight:600;
    background:linear-gradient(90deg,#a78bfa,#60a5fa,#34d399);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  }}
  .header .badge{{
    font-size:0.7rem;padding:3px 10px;border-radius:20px;
    background:rgba(52,211,153,0.15);color:#34d399;font-weight:500;
    animation:pulse 2s ease-in-out infinite;
  }}
  @keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:0.5}}}}
  .container{{padding:24px 32px;max-width:1600px;margin:0 auto}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:20px;margin-bottom:24px}}
  .card{{
    background:rgba(255,255,255,0.04);
    border:1px solid rgba(255,255,255,0.07);
    border-radius:16px;
    backdrop-filter:blur(16px);
    overflow:hidden;
    transition:transform 0.2s,box-shadow 0.2s;
  }}
  .card:hover{{transform:translateY(-2px);box-shadow:0 8px 32px rgba(0,0,0,0.3)}}
  .card-header{{
    padding:16px 20px;
    display:flex;justify-content:space-between;align-items:center;
    border-bottom:1px solid rgba(255,255,255,0.06);
  }}
  .card-header h2{{font-size:1rem;font-weight:600;color:#c4b5fd}}
  .stats-row{{display:flex;gap:12px}}
  .stat{{
    text-align:center;padding:6px 14px;
    background:rgba(255,255,255,0.04);border-radius:10px;
  }}
  .stat .val{{font-size:1.5rem;font-weight:700;line-height:1}}
  .stat .lbl{{font-size:0.65rem;color:#9ca3af;margin-top:2px;text-transform:uppercase;letter-spacing:0.5px}}
  .stat.persons .val{{color:#a78bfa}}
  .stat.avg .val{{color:#60a5fa}}
  .chart-wrap{{padding:16px 20px;height:220px}}
  .stream-section{{
    margin-top:24px;
  }}
  .stream-card{{
    background:rgba(255,255,255,0.04);
    border:1px solid rgba(255,255,255,0.07);
    border-radius:16px;
    backdrop-filter:blur(16px);
    overflow:hidden;
  }}
  .stream-card .card-header h2{{color:#34d399}}
  .stream-card img{{
    width:100%;display:block;border-radius:0 0 16px 16px;
  }}
  .footer{{
    text-align:center;padding:20px;color:#6b7280;font-size:0.75rem;
  }}
</style>
</head>
<body>
<div class="header">
  <h1>&#x1F4F7; YOLO Person Counter</h1>
  <span class="badge">&#x25CF; LIVE</span>
</div>
<div class="container">
  <div class="grid" id="cards"></div>
  <div class="stream-section">
    <div class="stream-card">
      <div class="card-header">
        <h2>&#x1F3A5; Live Stream Preview</h2>
      </div>
      <img id="stream" src="/stream.mjpg" alt="Live stream"
           onerror="setTimeout(()=>{{this.src='/stream.mjpg?'+Date.now()}},2000)">
    </div>
  </div>
</div>
<div class="footer">YOLO Person Counter &mdash; 30-second averaging &mdash; auto-refresh 2s</div>

<script>
const charts = {{}};
const COLORS = [
  {{line:'rgba(167,139,250,1)',  bg:'rgba(167,139,250,0.15)'}},
  {{line:'rgba(96,165,250,1)',   bg:'rgba(96,165,250,0.15)'}},
  {{line:'rgba(52,211,153,1)',   bg:'rgba(52,211,153,0.15)'}},
  {{line:'rgba(251,191,36,1)',   bg:'rgba(251,191,36,0.15)'}},
  {{line:'rgba(248,113,113,1)',  bg:'rgba(248,113,113,0.15)'}},
];

function ensureCard(name, idx) {{
  if (document.getElementById('card-'+name)) return;
  const c = COLORS[idx % COLORS.length];
  const html = `
    <div class="card" id="card-${{name}}">
      <div class="card-header">
        <h2>&#x1F4F9; ${{name}}</h2>
        <div class="stats-row">
          <div class="stat persons"><div class="val" id="cur-${{name}}">0</div><div class="lbl">Now</div></div>
          <div class="stat avg"><div class="val" id="avg-${{name}}">0</div><div class="lbl">Avg (30s)</div></div>
        </div>
      </div>
      <div class="chart-wrap"><canvas id="chart-${{name}}"></canvas></div>
    </div>`;
  document.getElementById('cards').insertAdjacentHTML('beforeend', html);

  const ctx = document.getElementById('chart-'+name).getContext('2d');
  charts[name] = new Chart(ctx, {{
    type:'line',
    data:{{labels:[],datasets:[
      {{label:'Avg persons', data:[], borderColor:c.line, backgroundColor:c.bg, fill:true,
        tension:0.35, pointRadius:3, pointBackgroundColor:c.line, borderWidth:2}},
      {{label:'Max', data:[], borderColor:'rgba(248,113,113,0.6)', borderDash:[4,4],
        borderWidth:1, pointRadius:0, fill:false}},
      {{label:'Min', data:[], borderColor:'rgba(52,211,153,0.6)', borderDash:[4,4],
        borderWidth:1, pointRadius:0, fill:false}},
    ]}},
    options:{{
      responsive:true, maintainAspectRatio:false,
      animation:{{duration:400}},
      scales:{{
        x:{{ticks:{{color:'#6b7280',maxRotation:0,maxTicksLimit:10}},grid:{{color:'rgba(255,255,255,0.04)'}}}},
        y:{{beginAtZero:true,ticks:{{color:'#6b7280',precision:0}},grid:{{color:'rgba(255,255,255,0.04)'}}}}
      }},
      plugins:{{
        legend:{{labels:{{color:'#9ca3af',boxWidth:12,padding:8,font:{{size:11}}}}}}
      }}
    }}
  }});
}}

function refreshStats() {{
  fetch('/api/stats')
    .then(r=>r.json())
    .then(data=>{{
      const cams = data.cameras;
      let idx = 0;
      for (const [name,info] of Object.entries(cams)) {{
        ensureCard(name, idx++);
        document.getElementById('cur-'+name).textContent = info.current_persons;
        document.getElementById('avg-'+name).textContent = info.current_avg;
        const chart = charts[name];
        const labels = info.history.map(h=>h.timestamp.substring(11,19));
        const avgData = info.history.map(h=>h.avg_persons);
        const maxData = info.history.map(h=>h.max_persons);
        const minData = info.history.map(h=>h.min_persons);
        chart.data.labels = labels;
        chart.data.datasets[0].data = avgData;
        chart.data.datasets[1].data = maxData;
        chart.data.datasets[2].data = minData;
        chart.update();
      }}
    }})
    .catch(()=>{{}});
}}

refreshStats();
setInterval(refreshStats, 2000);
</script>
</body>
</html>"""  # noqa: E501


def start_preview_server(
    state: PreviewState,
    host: str,
    port: int,
    person_counters: dict[str, PersonCounter] | None = None,
) -> server.ThreadingHTTPServer:
    _counters = person_counters or {}
    _dashboard_html = _build_dashboard_html(host, port).encode("utf-8")

    class Handler(server.BaseHTTPRequestHandler):
        _placeholder = _make_placeholder_jpeg()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(_dashboard_html)))
                self.end_headers()
                self.wfile.write(_dashboard_html)
                return

            if self.path == "/api/stats" or self.path.startswith("/api/stats?"):
                cameras = {}
                for name, counter in _counters.items():
                    cameras[name] = counter.get_stats()
                payload = json.dumps({"cameras": cameras}, ensure_ascii=False)
                body = payload.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path != "/stream.mjpg" and not self.path.startswith("/stream.mjpg?"):
                self.send_error(404)
                return

            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            try:
                while state.running:
                    with state.lock:
                        frame = state.latest_jpeg or self._placeholder
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    time.sleep(1.0 / PREVIEW_MAX_FPS)
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format, *args):
            return

    httpd = server.ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def main() -> int:
    can_show = SHOW_WINDOW and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if os.environ.get("YOLO_SHOW_WINDOW") == "1":
        can_show = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if SHOW_WINDOW and not can_show:
        print("[WARN] Brak DISPLAY/WAYLAND - podgląd okna wyłączony (tryb headless).")
    if not can_show and not ENABLE_WEB_PREVIEW:
        print("[WARN] Wizualizacja jest wyłączona (SHOW_WINDOW=False i ENABLE_WEB_PREVIEW=False).")

    model = YOLO(MODEL_WEIGHTS)
    device = "cpu"
    use_half = False
    try:
        import torch

        if torch.cuda.is_available():
            device = "0"
            use_half = True
    except Exception:
        pass

    print(f"[INFO] Inference device={device} imgsz={MODEL_IMGSZ} skip={PROCESS_EVERY_NTH_FRAME}")

    target_classes = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck

    # Create person counters per camera
    person_counters: dict[str, PersonCounter] = {}
    for source_name, _ in STREAM_SOURCES:
        person_counters[source_name] = PersonCounter(source_name)

    preview_state = PreviewState()
    preview_server = None
    if ENABLE_WEB_PREVIEW:
        preview_server = start_preview_server(
            preview_state, WEB_PREVIEW_HOST, WEB_PREVIEW_PORT,
            person_counters=person_counters,
        )
        print(f"[INFO] Dashboard: http://{WEB_PREVIEW_HOST}:{WEB_PREVIEW_PORT}")
        print(f"[INFO] API stats: http://{WEB_PREVIEW_HOST}:{WEB_PREVIEW_PORT}/api/stats")

    model_lock = threading.Lock()
    pipelines = []
    for source_name, source_url in STREAM_SOURCES:
        frame_state = FrameState()
        inf_state = InferenceState()
        counter = person_counters.get(source_name)

        cap_thread = threading.Thread(
            target=capture_worker,
            args=(source_name, frame_state, source_url),
            daemon=True,
            name=f"capture-{source_name.lower()}",
        )
        cap_thread.start()

        inf_thread = threading.Thread(
            target=inference_worker,
            args=(
                source_name, frame_state, inf_state, model,
                model_lock, device, use_half, target_classes, counter,
            ),
            daemon=True,
            name=f"infer-{source_name.lower()}",
        )
        inf_thread.start()

        pipelines.append({
            "name": source_name,
            "frame_state": frame_state,
            "inf_state": inf_state,
            "counter": counter,
            "cap_thread": cap_thread,
            "inf_thread": inf_thread,
        })

    interval = 1.0 / PREVIEW_MAX_FPS
    try:
        while True:
            # Compose multi-panel view for MJPEG stream
            frames = []
            names = []
            for pipe in pipelines:
                ann, _ = pipe["inf_state"].read()
                frames.append(ann)
                names.append(pipe["name"])

            # Support any number of cameras (pair into rows of 2)
            if len(frames) == 1:
                combined = frames[0] if frames[0] is not None else _make_placeholder_frame(names[0])
            elif len(frames) == 2:
                combined = compose_two_panel(frames[0], frames[1], names[0], names[1])
            else:
                # For 3+ cameras, stack rows of 2
                rows = []
                for i in range(0, len(frames), 2):
                    if i + 1 < len(frames):
                        row = compose_two_panel(frames[i], frames[i + 1], names[i], names[i + 1])
                    else:
                        f = frames[i] if frames[i] is not None else _make_placeholder_frame(names[i])
                        row = f
                    rows.append(row)
                # Resize all rows to same width
                max_w = max(r.shape[1] for r in rows)
                resized = []
                for r in rows:
                    if r.shape[1] != max_w:
                        new_h = int(r.shape[0] * max_w / r.shape[1])
                        r = cv2.resize(r, (max_w, new_h), interpolation=cv2.INTER_AREA)
                    resized.append(r)
                combined = np.vstack(resized)

            if ENABLE_WEB_PREVIEW:
                preview_state.update(combined)
            if can_show:
                cv2.imshow("YOLOv8: multi preview", combined)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            time.sleep(interval)
    finally:
        for pipe in pipelines:
            pipe["inf_state"].running = False
            pipe["frame_state"].running = False
        for pipe in pipelines:
            pipe["cap_thread"].join(timeout=1.0)
            pipe["inf_thread"].join(timeout=1.0)
        preview_state.running = False
        if preview_server is not None:
            preview_server.shutdown()
            preview_server.server_close()
        if can_show:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
