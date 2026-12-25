"""Service entrypoint: per camera a listener thread and an ALPR worker; queue retry.

Usage:
    python -m plate_reader                    # normal service
    python -m plate_reader --log-events       # log raw camera events (discovery)
    python -m plate_reader --image photo.jpg  # one-shot ALPR on a local image
    python -m plate_reader --image photo.jpg --save   # ...and store it in PocketBase
"""

import argparse
import logging
import queue
import signal
import sys
import threading
import time
from pathlib import Path

from .alpr import (SAME_VEHICLE_MAX_EDITS, PlateRecognizer, plate_direction, plate_direction_v2,
                   select_best_reads)
from .config import load_config
from .dedup import PlateDeduper, edit_distance
from .failures import save_failed
from .hikvision import HikvisionCamera
from .passages import PassageBuilder
from .remote_sync import RemoteSync, fetch_photo, passage_fields
from .shadow import ShadowRecorder
from .store import PocketBaseStore
from .webserver import start_webserver

log = logging.getLogger("plate_reader")

QUEUE_RETRY_INTERVAL = 30
FOLLOW_GROWTH = 1.05  # a plate "grew" if it is at least 5% taller than the biggest so far
FOLLOW_PATIENCE = 2   # stop following after this many frames without growth or without the plate


class Service:
    def __init__(self, config):
        self.config = config
        self.stop_event = threading.Event()
        # One job queue and ALPR worker per camera, so following a vehicle on one
        # camera never delays the other. Items: ([jpeg_bytes], event_type).
        self.jobs = {cam.name: queue.Queue(maxsize=4) for cam in config.cameras}
        self._cameras = {cam.name: HikvisionCamera(cam) for cam in config.cameras}  # for follow-up shots
        self.store = PocketBaseStore(config.pocketbase, config.queue_dir)
        self._last_trigger = {}  # camera name -> monotonic time (cooldown)
        self.deduper = PlateDeduper(config.dedup_seconds)
        self.shadows = {}  # camera name -> ShadowRecorder (shadow mode only)
        if config.shadow.enabled:
            for cam in config.cameras:
                self.shadows[cam.name] = ShadowRecorder(cam, config.shadow, self.stop_event)

    # -- camera listeners -------------------------------------------------

    def camera_listener(self, cam_config, log_only: bool = False):
        camera = HikvisionCamera(cam_config)
        for event in camera.event_stream(self.stop_event):
            if log_only:
                log.info(
                    "[%s] EVENT type=%r target=%r desc=%r\n%s",
                    cam_config.name, event.event_type, event.detection_target,
                    event.description, event.raw_xml,
                )
                continue
            if not camera.event_matches(event):
                log.debug(
                    "[%s] Ignoring event type=%r target=%r",
                    cam_config.name, event.event_type, event.detection_target,
                )
                continue
            shadow = self.shadows.get(cam_config.name)
            if shadow:
                shadow.trigger(event.event_type)
            now = time.monotonic()
            last = self._last_trigger.get(cam_config.name, 0.0)
            if now - last < cam_config.cooldown_seconds:
                continue
            self._last_trigger[cam_config.name] = now
            log.info(
                "[%s] Vehicle event (type=%s), taking %d snapshot(s)",
                cam_config.name, event.event_type, cam_config.burst_count,
            )
            try:
                frames = camera.snapshot_burst(
                    cam_config.burst_count, cam_config.burst_interval)
            except Exception as exc:
                log.error("[%s] Snapshot failed: %s", cam_config.name, exc)
                continue
            try:
                self.jobs[cam_config.name].put_nowait((frames, event.event_type))
            except queue.Full:
                log.warning("[%s] ALPR queue full, dropping event", cam_config.name)

    # -- ALPR worker -------------------------------------------------------

    def alpr_worker(self, cam_config):
        recognizer = PlateRecognizer(self.config.alpr)  # one per worker: no shared ONNX sessions
        jobs = self.jobs[cam_config.name]
        while not self.stop_event.is_set():
            try:
                frames, event_type = jobs.get(timeout=1)
            except queue.Empty:
                continue
            try:
                self.process_snapshots(recognizer, cam_config, frames, event_type)
            except Exception:
                log.exception("[%s] Error processing snapshot", cam_config.name)

    def follow_vehicle(self, recognizer, cam_config, frames: list, frame_reads: list, target) -> None:
        """Keep shooting while the plate `target` is small and still growing.

        Appends the new frames and their reads to `frames` / `frame_reads`.
        Stops when the plate stops growing or disappears for FOLLOW_PATIENCE
        frames in a row, or after follow_max_seconds.
        """
        from .alpr import SAME_VEHICLE_MAX_EDITS
        from .dedup import edit_distance

        def same(r):
            return edit_distance(r.plate, target.plate) <= SAME_VEHICLE_MAX_EDITS

        biggest = max((r.height for _, reads in frame_reads for r in reads if same(r)), default=0)
        if not cam_config.follow_min_height or biggest >= cam_config.follow_min_height:
            return
        camera = self._cameras[cam_config.name]
        start = time.monotonic()
        deadline = start + cam_config.follow_max_seconds
        first_height, stale, added = biggest, 0, 0
        while time.monotonic() + cam_config.follow_interval < deadline and not self.stop_event.is_set():
            time.sleep(cam_config.follow_interval)
            try:
                jpeg = camera.snapshot()
            except Exception as exc:
                log.warning("[%s] Follow-up snapshot failed: %s", cam_config.name, exc)
                stale += 1
            else:
                reads = recognizer.read_plates(jpeg, cam_config.roi)
                height = max((r.height for r in reads if same(r)), default=0)
                if height:
                    frames.append(jpeg)
                    frame_reads.append((len(frames) - 1, reads))
                    added += 1
                if height >= biggest * FOLLOW_GROWTH:
                    biggest, stale = height, 0
                else:
                    stale += 1
            if stale >= FOLLOW_PATIENCE:
                break
        log.info("[%s] Followed %s for %.1fs: %d extra frame(s), plate %d -> %d px",
                 cam_config.name, target.plate, time.monotonic() - start, added,
                 first_height, biggest)

    def process_snapshots(self, recognizer, cam_config, frames: list, event_type: str):
        camera_name = cam_config.name
        frames = list(frames)
        frame_reads = []
        for idx, jpeg in enumerate(frames):
            reads = recognizer.read_plates(jpeg, cam_config.roi)
            frame_reads.append((idx, reads))  # all frames: the size trend gives the direction
        burst = len(frame_reads)
        best = select_best_reads(frame_reads)
        if best:
            self.follow_vehicle(recognizer, cam_config, frames, frame_reads, best[0][1])
            best = select_best_reads(frame_reads)
        shadow = self.shadows.get(camera_name)
        if shadow:
            shadow.note_result({
                "frames": len(frames),
                "analysed": len(frame_reads),
                "reads": [{"frame": i, "plate": r.plate, "conf": round(r.confidence, 3),
                           "valid": r.valid} for i, reads in frame_reads for r in reads],
                "best": best[0][1].plate if best else None,
            })
        if not best:
            log.info("[%s] No plate found in %d snapshot(s)", camera_name, len(frames))
            save_failed(self.config.failed_dir, self.config.failed_max_files,
                        camera_name, frames)
            return
        direction = plate_direction([
            max((r.height for r in reads
                 if edit_distance(r.plate, best[0][1].plate) <= SAME_VEHICLE_MAX_EDITS), default=0)
            for _, reads in frame_reads])
        direction = self._direction(camera_name, best[0][1].plate, frame_reads, burst, direction)
        for idx, read in best:
            now = time.monotonic()
            dup_of = self.deduper.find_duplicate(camera_name, read.plate, read.confidence, now)
            if dup_of:
                log.info("[%s] Plate %s (conf=%.2f) duplicates %s within dedup window, skipping",
                         camera_name, read.plate, read.confidence, dup_of)
                continue
            self.deduper.add(camera_name, read.plate, read.confidence, now)
            log.info("[%s] Plate %s (conf=%.2f, valid=%s, frame %d/%d, %d px, %s)",
                     camera_name, read.plate, read.confidence, read.valid,
                     idx + 1, len(frames), read.height, direction or "?")
            self.store.save(
                {
                    "plate": read.plate,
                    "confidence": round(read.confidence, 4),
                    "valid": read.valid,
                    "camera": camera_name,
                    "event_type": event_type,
                    "height": read.height,
                    "direction": direction,
                },
                frames[idx],
            )

    @staticmethod
    def _direction(camera_name, plate, frame_reads, burst, old):
        """Size+position direction (2+ sightings), falling back to the size-only one.

        Checked 2026-12-25 against two-camera passages: 61 right / 3 wrong vs
        34 / 0 for size only, which leaves far more reads without a direction.
        """
        samples = []
        for _, reads in frame_reads:
            same = [r for r in reads if edit_distance(r.plate, plate) <= SAME_VEHICLE_MAX_EDITS]
            r = max(same, key=lambda r: r.height, default=None)
            samples.append((r.height, r.bottom) if r else (0, 0))
        new = plate_direction_v2(samples, burst)
        log.info("[%s] Direction v2 %s: new=%s old=%s burst=%d samples=%s",
                 camera_name, plate, new or "?", old or "?", burst,
                 ";".join(f"{h}@{b}" if h else "-" for h, b in samples))
        return new or old

    def _passage_photo(self, passage: dict) -> "bytes | None":
        """A passage keeps no photo of its own: it points at its best read."""
        if not passage.get("photo_read"):
            return None
        try:
            read = self.store._api(
                "GET", f"/api/collections/{self.config.pocketbase.collection}/records/{passage['photo_read']}")
        except Exception:
            return None
        return fetch_photo(self.store, read)

    # -- queue retry -------------------------------------------------------

    def queue_retry_loop(self):
        while not self.stop_event.wait(QUEUE_RETRY_INTERVAL):
            try:
                self.store.retry_queue()
            except Exception:
                log.exception("Queue retry failed")

    # -- lifecycle -----------------------------------------------------------

    def run(self, log_only: bool = False):
        threads = []
        for cam in self.config.cameras:
            t = threading.Thread(
                target=self.camera_listener, args=(cam, log_only),
                name=f"cam-{cam.name}", daemon=True,
            )
            t.start()
            threads.append(t)
        if not log_only:
            for cam in self.config.cameras:
                worker = threading.Thread(target=self.alpr_worker, args=(cam,),
                                          name=f"alpr-{cam.name}", daemon=True)
                worker.start()
                threads.append(worker)
            retry = threading.Thread(target=self.queue_retry_loop, name="pb-retry", daemon=True)
            retry.start()
            threads.append(retry)
            state_dir = self.config.queue_dir.parent
            workers = []
            if self.config.passages.enabled:
                builder = PassageBuilder(self.config.passages, self.store, self.stop_event)
                workers.append(("passages", builder.run))
            if self.config.remote.enabled:
                sync = RemoteSync(self.config.remote, self.store,
                                  state_dir / "remote_sync.json", self.stop_event)
                workers.append(("remote-sync", sync.run))
                if self.config.passages.enabled:
                    psync = RemoteSync(self.config.remote, self.store,
                                       state_dir / "remote_sync_passages.json", self.stop_event,
                                       local_collection="passages",
                                       remote_collection=self.config.passages.remote_collection,
                                       fields=passage_fields,
                                       photo_getter=self._passage_photo)
                    workers.append(("remote-sync-passages", psync.run))
            for name, target in workers:
                t = threading.Thread(target=target, name=name, daemon=True)
                t.start()
                threads.append(t)
        if not log_only:
            for name, shadow in self.shadows.items():
                t = threading.Thread(target=shadow.run, name=f"shadow-{name}", daemon=True)
                t.start()
                threads.append(t)
            if self.shadows:
                log.info("Shadow mode on: recording sequences to %s", self.config.shadow.dir)
        if self.config.web.enabled:
            threads.extend(start_webserver(self.config, self.stop_event, self.store))

        log.info("Service started with %d camera(s)%s",
                 len(self.config.cameras), " [log-events mode]" if log_only else "")
        try:
            while not self.stop_event.is_set():
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_event.set()
            log.info("Shutting down")


def run_single_image(config, image_path: str, save: bool):
    jpeg = Path(image_path).read_bytes()
    recognizer = PlateRecognizer(config.alpr)
    reads = recognizer.read_plates(jpeg)
    if not reads:
        print("No plate detected")
        return 1
    for read in reads:
        print(f"plate={read.plate} confidence={read.confidence:.3f} valid={read.valid}")
    if save:
        store = PocketBaseStore(config.pocketbase, config.queue_dir)
        best = reads[0]
        stored = store.save(
            {
                "plate": best.plate,
                "confidence": round(best.confidence, 4),
                "valid": best.valid,
                "camera": "cli",
                "event_type": "manual",
            },
            jpeg,
        )
        print("Stored in PocketBase" if stored else "PocketBase offline, record queued")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Hikvision -> ALPR -> PocketBase service")
    parser.add_argument("--config", help="Path to config.toml")
    parser.add_argument("--log-events", action="store_true",
                        help="Log all raw camera events (no ALPR), to discover event types")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete the oldest images if the disk is above the high watermark, then exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="With --cleanup: only report what would be deleted")
    parser.add_argument("--image", help="Run ALPR on a single image file and exit")
    parser.add_argument("--save", action="store_true",
                        help="With --image: also store the result in PocketBase")
    args = parser.parse_args()

    config = load_config(args.config)
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if args.cleanup:
        from .cleanup import run_cleanup
        store = PocketBaseStore(config.pocketbase, config.queue_dir)
        sys.exit(run_cleanup(config, store, args.dry_run))

    if args.image:
        sys.exit(run_single_image(config, args.image, args.save))

    service = Service(config)
    signal.signal(signal.SIGTERM, lambda *_: service.stop_event.set())
    service.run(log_only=args.log_events)


if __name__ == "__main__":
    main()
