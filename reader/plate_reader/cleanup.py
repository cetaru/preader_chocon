"""Free disk space by deleting the oldest images when the disk fills up.

Order: shadow-mode sequences first (evaluation data), then snapshots of failed events (diagnostic only), then the photos
attached to the oldest plate_reads records. The records themselves (plate,
camera, confidence, ...) are kept; only the photo file is removed. The newest
`keep_latest_photos` photos are never touched.

Run from cron:  python -m plate_reader --cleanup [--dry-run]
"""

import logging
import shutil
import time

log = logging.getLogger(__name__)

BATCH = 20
MAX_RECORDS_PER_RUN = 5000
ASSUMED_PHOTO_BYTES = 180_000  # only used to estimate usage in --dry-run


def disk_used_pct(path) -> float:
    usage = shutil.disk_usage(path)
    return 100.0 * usage.used / usage.total


def run_cleanup(config, store, dry_run: bool = False) -> int:
    cfg = config.cleanup
    total = shutil.disk_usage(config.queue_dir).total
    used = disk_used_pct(config.queue_dir)
    if used < cfg.high_watermark:
        log.debug("Disk usage %.1f%% < %.0f%%, nothing to clean", used, cfg.high_watermark)
        return 0
    log.info("Disk usage %.1f%% >= %.0f%%: cleaning down to %.0f%%%s",
             used, cfg.high_watermark, cfg.low_watermark, " [dry-run]" if dry_run else "")

    def after(freed_bytes: int) -> float:
        # Real usage after a deletion; a dry run only estimates it.
        return used - 100.0 * freed_bytes / total if dry_run else disk_used_pct(config.queue_dir)

    freed = 0
    # 0) Shadow-mode sequences (whole folders, oldest first).
    from .shadow import dir_size, sequences
    n_seq = 0
    for seq in sequences(config.shadow.dir):
        if used <= cfg.low_watermark:
            break
        size = dir_size(seq)
        if not dry_run:
            shutil.rmtree(seq, ignore_errors=True)
        n_seq += 1
        freed += size
        used = after(freed)
    if n_seq:
        log.info("Deleted %d shadow sequence(s)", n_seq)

    # 1) Snapshots of events where no plate was found.
    n_failed = 0
    failed = sorted(config.failed_dir.glob("*.jpg"), key=lambda f: f.stat().st_mtime)
    for f in failed:
        if used <= cfg.low_watermark:
            break
        size = f.stat().st_size
        if not dry_run:
            f.unlink(missing_ok=True)
        n_failed += 1
        freed += size
        used = after(freed)
    if n_failed:
        log.info("Deleted %d failed-event snapshot(s)", n_failed)

    # 2) Photos of the oldest plate reads (records are kept).
    n_photos = 0
    if used > cfg.low_watermark:
        protected = {r["id"] for r in store.list_with_photo(cfg.keep_latest_photos, oldest_first=False)}
        while used > cfg.low_watermark and n_photos < MAX_RECORDS_PER_RUN:
            batch = [r for r in store.list_with_photo(BATCH + len(protected), oldest_first=True)
                     if r["id"] not in protected][:BATCH]
            if not batch:
                break
            for rec in batch:
                if not dry_run:
                    store.clear_photo(rec["id"])
                n_photos += 1
                freed += ASSUMED_PHOTO_BYTES
            if dry_run:
                used = after(freed)
                if n_photos >= BATCH * 5:  # a dry run lists, it does not loop forever
                    break
            else:
                time.sleep(1)  # PocketBase removes the files asynchronously
                used = disk_used_pct(config.queue_dir)
        if n_photos:
            log.info("%s photo(s) of the oldest plate reads", "Would clear" if dry_run else "Cleared")

    if used > cfg.low_watermark:
        log.warning("Disk still at %.1f%% after cleanup (target %.0f%%); "
                    "only protected or non-image data is left", used, cfg.low_watermark)
    else:
        log.info("Disk usage now %.1f%%", used)
    return 0
