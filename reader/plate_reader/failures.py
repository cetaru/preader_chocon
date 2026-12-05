"""Keep snapshots of events where no plate was found, for later diagnosis."""

import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


def save_failed(directory: Path, max_files: int, camera: str, frames: list) -> None:
    """Write the frames of a no-plate event; prune the oldest beyond max_files."""
    if max_files <= 0:
        return
    try:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for i, jpeg in enumerate(frames):
            (directory / f"{stamp}_{camera}_{i}.jpg").write_bytes(jpeg)
        files = sorted(directory.glob("*.jpg"), key=lambda f: f.stat().st_mtime)
        for old in files[: max(0, len(files) - max_files)]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Could not save failed snapshots: %s", exc)
