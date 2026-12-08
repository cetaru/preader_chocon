"""Shadow mode: record frame sequences around vehicle events for offline evaluation.

Runs alongside the normal flow and changes nothing in it. When a camera event
matches, a per-camera recorder snapshots the camera at `fps` until `seconds`
after the last matching event (so a car that keeps triggering keeps being
recorded), capped at `max_seconds`. Each sequence is a folder:

    <dir>/<camera>/<YYYYmmdd-HHMMSS>/
        000123.jpg      # milliseconds since the sequence started
        meta.json       # camera, start time, event times, frame times, snapshot errors
    <dir>/<camera>/baseline.jsonl   # what the normal flow read, one line per event
                                    # (matched to sequences by time when replaying)

Replay the sequences with tools/replay_shadow.py to compare trigger strategies.
The oldest sequences are deleted once the folder exceeds `max_mb`.
"""

import json
import logging
import shutil
import threading
import time
from pathlib import Path

import requests
from requests.auth import HTTPDigestAuth

log = logging.getLogger(__name__)


class ShadowRecorder:
    def __init__(self, cam_config, shadow_config, stop_event):
        self.cam = cam_config
        self.cfg = shadow_config
        self.stop_event = stop_event
        self.root = Path(shadow_config.dir) / cam_config.name
        self.session = requests.Session()
        self.session.auth = HTTPDigestAuth(cam_config.username, cam_config.password)
        self.url = (f"{cam_config.base_url}/ISAPI/Streaming/channels/"
                    f"{cam_config.snapshot_channel}/picture")
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._deadline = 0.0
        self._meta = None  # dict of the sequence being recorded
        self._pending_event = None  # event that started the next sequence

    # -- called from other threads ----------------------------------------

    def trigger(self, event_type: str) -> None:
        """A matching event arrived: start a sequence or extend the current one."""
        now = time.time()
        with self._lock:
            self._deadline = now + self.cfg.seconds
            if self._meta is not None:
                self._meta["events"].append({"t": round(now, 3), "type": event_type})
            elif self._pending_event is None:
                self._pending_event = {"t": round(now, 3), "type": event_type}
        self._wake.set()

    def note_result(self, result: dict) -> None:
        """Append what the normal flow read for one event to baseline.jsonl."""
        line = json.dumps({"t": round(time.time(), 3), **result})
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with open(self.root / "baseline.jsonl", "a") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            log.warning("[%s] Could not write shadow baseline: %s", self.cam.name, exc)

    # -- recorder thread --------------------------------------------------

    def run(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        while not self.stop_event.is_set():
            if not self._wake.wait(timeout=1):
                continue
            self._wake.clear()
            with self._lock:
                if time.time() >= self._deadline:
                    self._pending_event = None
                    continue
            try:
                self._record_sequence()
            except Exception:
                log.exception("[%s] Shadow recording failed", self.cam.name)
                with self._lock:
                    self._meta = None

    def _record_sequence(self) -> None:
        start = time.time()
        folder = self.root / time.strftime("%Y%m%d-%H%M%S", time.localtime(start))
        folder.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._meta = {
                "camera": self.cam.name,
                "start": round(start, 3),
                "fps": self.cfg.fps,
                "roi": self.cam.roi,
                "events": [self._pending_event or {"t": round(start, 3), "type": "?"}],
                "frames": [],
                "errors": 0,
            }
            self._pending_event = None
        hard_stop = start + self.cfg.max_seconds
        period = 1.0 / self.cfg.fps
        next_shot = start
        while not self.stop_event.is_set():
            now = time.time()
            with self._lock:
                deadline = min(self._deadline, hard_stop)
            if now >= deadline:
                break
            if now < next_shot:
                time.sleep(next_shot - now)
            next_shot = max(next_shot + period, time.time())
            t = time.time()
            try:
                resp = self.session.get(self.url, timeout=5)
                resp.raise_for_status()
                if "image" not in resp.headers.get("Content-Type", ""):
                    raise RuntimeError("non-image response")
            except Exception as exc:
                with self._lock:
                    self._meta["errors"] += 1
                log.debug("[%s] Shadow snapshot failed: %s", self.cam.name, exc)
                continue
            ms = int((t - start) * 1000)
            (folder / f"{ms:06d}.jpg").write_bytes(resp.content)
            with self._lock:
                self._meta["frames"].append({"file": f"{ms:06d}.jpg", "t": round(t, 3)})

        with self._lock:
            meta, self._meta = self._meta, None
        meta["end"] = round(time.time(), 3)
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))
        log.info("[%s] Shadow sequence %s: %d frames, %d events, %d errors",
                 self.cam.name, folder.name, len(meta["frames"]),
                 len(meta["events"]), meta["errors"])
        prune(Path(self.cfg.dir), self.cfg.max_mb)


def sequences(root: Path) -> list:
    """All sequence folders under root (any camera), oldest first."""
    return sorted((d for d in Path(root).glob("*/*") if d.is_dir()), key=lambda d: d.name)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune(root: Path, max_mb: float) -> None:
    """Delete the oldest sequences until the shadow folder is under max_mb."""
    seqs = sequences(root)
    sizes = [dir_size(s) for s in seqs]
    total = sum(sizes)
    limit = max_mb * 1024 * 1024
    for seq, size in zip(seqs, sizes):
        if total <= limit:
            break
        shutil.rmtree(seq, ignore_errors=True)
        total -= size
