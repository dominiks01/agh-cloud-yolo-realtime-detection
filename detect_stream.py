import os
import re
import subprocess
import threading
import time
from http import server
from urllib import request
from urllib.parse import urlparse
import cv2
import numpy as np
from ultralytics import YOLO

STREAM_URL_IWKOWA = "https://streaming.km-net.pl/hls/Iwkowa/"
STREAM_URL_ZAKLICZYN = "https://streaming.km-net.pl/hls/zakliczyn_rynek/"
STREAM_SOURCES = [
    ("IWKOWA", STREAM_URL_IWKOWA),
    ("ZAKLICZYN", STREAM_URL_ZAKLICZYN),
]

SHOW_WINDOW = False
ENABLE_WEB_PREVIEW = True
WEB_PREVIEW_HOST = "127.0.0.1"
WEB_PREVIEW_PORT = 8765
MODEL_CONF = 0.25
MODEL_IMGSZ = 480
MODEL_WEIGHTS = "yolov8s.pt"
PROCESS_EVERY_NTH_FRAME = 2
PREVIEW_MAX_FPS = 20
PREVIEW_MAX_WIDTH = 1280
JPEG_QUALITY = 72
CAPTURE_WIDTH = 1280
STREAM_FPS = 12

REQUEST_HEADERS = {
    "Accept": "*/*",
    "Origin": "https://streaming.km-net.pl",
    "Referer": "https://streaming.km-net.pl/",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:147.0) Gecko/20100101 Firefox/147.0",
}

def _request_headers_for(url: str) -> dict[str, str]:
    headers = dict(REQUEST_HEADERS)
    headers["Host"] = urlparse(url).netloc
    return headers

_FFMPEG_HEADERS = (
    "User-Agent: Mozilla/5.0 (X11; Linux x86_64; rv:147.0) Gecko/20100101 Firefox/147.0\r\n"
    "Accept: */*\r\n"
    "Origin: https://streaming.km-net.pl\r\n"
    "Referer: https://streaming.km-net.pl/\r\n"
)

def _probe_dimensions(url: str) -> tuple[int, int]:
    cmd = [
        "ffprobe", "-v", "error",
        "-headers", _FFMPEG_HEADERS,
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
        "-headers", _FFMPEG_HEADERS,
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
        self.running = True

    def publish(self, frame, detections: int) -> None:
        with self.lock:
            self.latest_annotated = frame
            self.detections = detections

    def read(self):
        with self.lock:
            return self.latest_annotated, self.detections


def inference_worker(
    source_name: str,
    frame_state: FrameState,
    inf_state: InferenceState,
    model,
    model_lock: threading.Lock,
    device: str,
    use_half: bool,
    target_classes: list[int],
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
            inf_state.publish(annotated, count)

            if frame_id % 20 == 0:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(f"[YOLO][{source_name}] frame={frame_id} det={count} yolo_fps={frame_id/dt:.1f}")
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


def start_preview_server(state: PreviewState, host: str, port: int) -> server.ThreadingHTTPServer:
    class Handler(server.BaseHTTPRequestHandler):
        _placeholder = _make_placeholder_jpeg()

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (
                    "<html><head><meta charset='utf-8'><title>YOLO preview</title>"
                    "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}</style></head>"
                    "<body>"
                    "<div style='padding:8px'>YOLOv8n person/car &mdash; "
                    f"<a href='http://{host}:{port}/stream.mjpg' style='color:#8f8'>stream.mjpg</a></div>"
                    "<img id='s' src='/stream.mjpg' style='width:100%;max-width:1280px;display:block;margin:auto'"
                    " onerror=\"setTimeout(()=>{{document.getElementById('s').src='/stream.mjpg?'+Date.now()}},1000)\">"
                    "</body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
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

    preview_state = PreviewState()
    preview_server = None
    if ENABLE_WEB_PREVIEW:
        preview_server = start_preview_server(preview_state, WEB_PREVIEW_HOST, WEB_PREVIEW_PORT)
        print(f"[INFO] Podgląd web: http://{WEB_PREVIEW_HOST}:{WEB_PREVIEW_PORT}")

    target_classes = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck

    model_lock = threading.Lock()
    pipelines = []
    for source_name, source_url in STREAM_SOURCES:
        frame_state = FrameState()
        inf_state = InferenceState()

        cap_thread = threading.Thread(
            target=capture_worker,
            args=(source_name, frame_state, source_url),
            daemon=True,
            name=f"capture-{source_name.lower()}",
        )
        cap_thread.start()

        inf_thread = threading.Thread(
            target=inference_worker,
            args=(source_name, frame_state, inf_state, model, model_lock, device, use_half, target_classes),
            daemon=True,
            name=f"infer-{source_name.lower()}",
        )
        inf_thread.start()

        pipelines.append({
            "name": source_name,
            "frame_state": frame_state,
            "inf_state": inf_state,
            "cap_thread": cap_thread,
            "inf_thread": inf_thread,
        })

    interval = 1.0 / PREVIEW_MAX_FPS
    try:
        while True:
            left_annotated, _ = pipelines[0]["inf_state"].read()
            right_annotated, _ = pipelines[1]["inf_state"].read()
            combined = compose_two_panel(
                left_annotated,
                right_annotated,
                pipelines[0]["name"],
                pipelines[1]["name"],
            )

            if ENABLE_WEB_PREVIEW:
                preview_state.update(combined)
            if can_show:
                cv2.imshow("YOLOv8: dual preview", combined)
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
