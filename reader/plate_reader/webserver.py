"""HTTP server exposing the latest snapshot of each camera.

One poller thread per camera refreshes its snapshot every N seconds
(web.snapshot_interval); requests are served from the in-memory cache so
external applications never hit the cameras directly.

Endpoints:
    GET /cameras                    -> JSON status of all cameras
    GET /cameras/<name>/latest.jpg  -> latest cached JPEG for that camera
                                       (404 unknown camera, 503 no image yet)
    GET /plates/latest              -> JSON with the newest plate reads, newest first
        ?limit=N      how many (default 10, max 100)
        ?valid=all    include reads that do not match an Argentine plate format
                      (default: only valid reads)
"""

import json
import logging
import threading
import time
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .hikvision import HikvisionCamera

log = logging.getLogger(__name__)


class SnapshotCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._images = {}  # camera name -> (jpeg bytes, epoch seconds)
        self._errors = {}  # camera name -> last error string

    def set_image(self, name: str, jpeg: bytes):
        with self._lock:
            self._images[name] = (jpeg, time.time())
            self._errors.pop(name, None)

    def set_error(self, name: str, error: str):
        with self._lock:
            self._errors[name] = error

    def get_image(self, name: str):
        with self._lock:
            return self._images.get(name)

    def status(self) -> dict:
        with self._lock:
            out = {}
            for name, (jpeg, ts) in self._images.items():
                out[name] = {
                    "has_image": True,
                    "size_bytes": len(jpeg),
                    "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts)),
                    "age_seconds": round(time.time() - ts, 1),
                    "url": f"/cameras/{name}/latest.jpg",
                }
            for name, error in self._errors.items():
                entry = out.setdefault(
                    name, {"has_image": False, "url": f"/cameras/{name}/latest.jpg"}
                )
                entry["last_error"] = error
            return out


def snapshot_poller(cam_config, cache: SnapshotCache, interval: float, stop_event):
    """Refresh one camera's snapshot every `interval` seconds until stopped."""
    camera = HikvisionCamera(cam_config)
    cache.set_error(cam_config.name, "no snapshot taken yet")
    while not stop_event.is_set():
        try:
            cache.set_image(cam_config.name, camera.snapshot())
        except Exception as exc:
            log.debug("[%s] Snapshot poll failed: %s", cam_config.name, exc)
            cache.set_error(cam_config.name, str(exc))
        stop_event.wait(interval)


DEFAULT_PLATES_LIMIT = 10
MAX_PLATES_LIMIT = 100


def make_handler(cache: SnapshotCache, known_cameras: list, store, pb_config):
    pb_port = urlparse(pb_config.url).port or 8090

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/cameras"
            if path == "/plates/latest":
                self._plates_latest(parse_qs(parsed.query))
                return
            if path in ("/cameras", "/"):
                self._send_json({"cameras": cache.status()})
                return
            if path.startswith("/cameras/") and path.endswith("/latest.jpg"):
                name = path[len("/cameras/") : -len("/latest.jpg")]
                if name not in known_cameras:
                    self._send_json({"error": f"unknown camera '{name}'"}, status=404)
                    return
                entry = cache.get_image(name)
                if entry is None:
                    self._send_json({"error": "no image available yet"}, status=503)
                    return
                jpeg, ts = entry
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Captured-At", str(int(ts)))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            self._send_json({"error": "not found"}, status=404)

        def _plates_latest(self, query: dict):
            try:
                limit = int(query.get("limit", [DEFAULT_PLATES_LIMIT])[0])
            except ValueError:
                self._send_json({"error": "limit must be an integer"}, status=400)
                return
            limit = max(1, min(limit, MAX_PLATES_LIMIT))
            # Valid reads only, unless the client explicitly asks for everything.
            valid_only = query.get("valid", ["true"])[0].lower() not in ("all", "false", "0", "no")
            try:
                records = store.list_latest(limit, valid_only)
            except Exception as exc:
                log.warning("plates/latest: PocketBase query failed: %s", exc)
                self._send_json({"error": "database unavailable"}, status=502)
                return
            # Photo URLs point at PocketBase on the host the client used to reach us.
            host = (self.headers.get("Host") or "localhost").rsplit(":", 1)[0]
            plates = []
            for rec in records:
                photo = rec.get("photo")
                plates.append({
                    "id": rec.get("id"),
                    "plate": rec.get("plate"),
                    "confidence": rec.get("confidence"),
                    "valid": rec.get("valid"),
                    "camera": rec.get("camera"),
                    "event_type": rec.get("event_type"),
                    "created": rec.get("created"),
                    "photo_url": (
                        f"http://{host}:{pb_port}/api/files/{rec.get('collectionId')}"
                        f"/{rec.get('id')}/{photo}" if photo else None
                    ),
                })
            self._send_json({"count": len(plates), "plates": plates})

        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload, indent=2).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # journald noise; errors are surfaced via JSON responses

    return Handler


def start_webserver(config, stop_event, store) -> "list[threading.Thread]":
    """Start snapshot pollers and the HTTP server. Returns the started threads."""
    web = config.web
    cache = SnapshotCache()
    threads = []
    for cam in config.cameras:
        t = threading.Thread(
            target=snapshot_poller,
            args=(cam, cache, web.snapshot_interval, stop_event),
            name=f"poll-{cam.name}", daemon=True,
        )
        t.start()
        threads.append(t)

    handler = make_handler(cache, [cam.name for cam in config.cameras], store, config.pocketbase)
    server = ThreadingHTTPServer((web.host, web.port), handler)

    def serve_forever():
        log.info("Snapshot web server on http://%s:%d (interval=%ss)",
                 web.host, web.port, web.snapshot_interval)
        server.serve_forever(poll_interval=1)

    t = threading.Thread(target=serve_forever, name="web", daemon=True)
    t.start()
    threads.append(t)

    def shutdown_watcher():
        stop_event.wait()
        server.shutdown()

    threading.Thread(target=shutdown_watcher, name="web-shutdown", daemon=True).start()
    return threads
