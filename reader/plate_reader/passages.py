"""Group plate reads of both cameras into passages (one per vehicle crossing).

The two cameras sit back to back on the same gate, so a vehicle crossing is
usually read by both, sometimes minutes apart (waiting for the guard). A
background loop takes local reads not yet assigned to a passage and groups
them:

- same plate (within SAME_VEHICLE_MAX_EDITS characters of the group's best
  read) and less than `window` seconds after the group's last read;
- never mixing reads whose movement (entra / sale) contradicts the group's.

A group is closed once `window` seconds pass without new reads. Its plate is
voted over all reads (same rules as one event), its photo (photo_read) is the
read where the plate looks biggest, and its direction comes from:

- each read's direction relative to its camera (acerca / aleja), mapped to
  entra / sale with `entering` (cam-60 approaching = entering);
- the camera order: entering vehicles meet the outward-facing camera first.

The passage gets the id of its first read, so a crash between creating it and
linking the reads can't produce a duplicate.
"""

import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone

import requests

from .alpr import SAME_VEHICLE_MAX_EDITS, PlateRead, select_best_reads
from .dedup import edit_distance

log = logging.getLogger(__name__)

PAGE = 200


def parse_time(value: str) -> datetime:
    return datetime.strptime(value.replace("Z", ""), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)


class PassageBuilder:
    def __init__(self, cfg, store, stop_event):
        self.cfg = cfg
        self.store = store
        self.stop_event = stop_event
        self.entering = dict(cfg.entering)          # camera -> direction that means "entra"
        # the camera that sees entering vehicles approach faces outwards
        self.outside = [c for c, d in self.entering.items() if d == "acerca"]

    # -- movement -------------------------------------------------------------

    def movement(self, read: dict) -> str:
        d = read.get("direction") or ""
        want = self.entering.get(read.get("camera"))
        if not want or d not in ("acerca", "aleja"):
            return ""
        return "entra" if d == want else "sale"

    @staticmethod
    def _majority(votes: Counter) -> str:
        if not votes:
            return ""
        (top, n), *rest = votes.most_common()
        return "" if rest and rest[0][1] == n else top

    def group_movement(self, reads: list) -> str:
        votes = Counter(m for m in (self.movement(r) for r in reads) if m)
        cams = [r["camera"] for r in reads]
        if len(set(cams)) > 1 and self.outside:
            votes["entra" if cams[0] in self.outside else "sale"] += 1
        return self._majority(votes)

    # -- grouping -------------------------------------------------------------

    def _anchor(self, group: list) -> dict:
        return max(group, key=lambda r: (bool(r.get("valid")), r.get("confidence", 0)))

    def group(self, reads: list) -> list:
        """Split reads (sorted by time) into groups; returns lists of reads."""
        window = timedelta(seconds=self.cfg.window)
        groups = []
        for read in reads:
            t = read["_t"]
            mv = self.movement(read)
            best, best_d = None, None
            for g in groups:
                if t - g[-1]["_t"] > window:
                    continue
                d = edit_distance(read["plate"], self._anchor(g)["plate"])
                if d > SAME_VEHICLE_MAX_EDITS:
                    continue
                gm = self.group_movement(g)
                if mv and gm and mv != gm:
                    continue
                if best is None or d < best_d:
                    best, best_d = g, d
            if best is None:
                groups.append([read])
            else:
                best.append(read)
        return groups

    # -- PocketBase -------------------------------------------------------------

    def _pending(self) -> list:
        coll = self.store.config.collection
        out, page = [], 1
        while True:
            flt = 'passage = ""'
            if self.cfg.since:
                flt += f' && created >= "{self.cfg.since}"'
            data = self.store._api("GET", f"/api/collections/{coll}/records", params={
                "filter": flt, "sort": "created,id",
                "perPage": PAGE, "page": page, "skipTotal": 1,
            })
            items = data.get("items", [])
            out.extend(items)
            if len(items) < PAGE:
                return out
            page += 1

    def close(self, group: list):
        votes = [(i, [PlateRead(plate=r["plate"], confidence=r.get("confidence") or 0,
                                valid=bool(r.get("valid")), height=int(r.get("height") or 0))])
                 for i, r in enumerate(group)]
        idx, final = select_best_reads(votes)[0]
        # Old reads have no height: then select_best_reads falls back to confidence.
        cams = []
        for r in group:
            if r["camera"] not in cams:
                cams.append(r["camera"])
        pid = group[0]["id"]
        record = {
            "id": pid,
            "plate": final.plate,
            "valid": "true" if final.valid else "false",
            "confidence": round(final.confidence, 4),
            "direction": self.group_movement(group),
            "first_seen": group[0]["created"],
            "last_seen": group[-1]["created"],
            "cameras": ",".join(cams),
            "read_count": len(group),
            "read_ids": json.dumps([r["id"] for r in group]),
            # the photo stays in its read (no copy on the Pi's disk)
            "photo_read": next((r["id"] for r in [group[idx]] + group if r.get("photo")), ""),
        }
        try:
            self.store._api("POST", "/api/collections/passages/records", data=record)
        except requests.HTTPError as exc:
            if "not_unique" not in getattr(exc.response, "text", ""):
                raise
        for r in group:
            self.store._api("PATCH", f"/api/collections/{self.store.config.collection}/records/{r['id']}",
                            json={"passage": pid})
        log.info("Passage %s %s (%s, %d read(s) %s, %s .. %s)", final.plate,
                 record["direction"] or "?", "valid" if final.valid else "invalid",
                 len(group), record["cameras"], record["first_seen"][11:19], record["last_seen"][11:19])

    def build_once(self, now: "datetime | None" = None) -> int:
        now = now or datetime.now(timezone.utc)
        reads = self._pending()
        for r in reads:
            r["_t"] = parse_time(r["created"])
        closed = 0
        for g in self.group(reads):
            if (now - g[-1]["_t"]).total_seconds() > self.cfg.window and not self.stop_event.is_set():
                self.close(g)
                closed += 1
        return closed

    def run(self):
        log.info("Passages: window %.0fs, entering %s", self.cfg.window, self.entering)
        while not self.stop_event.is_set():
            try:
                self.build_once()
            except (requests.RequestException, OSError, KeyError, ValueError) as exc:
                log.warning("Passage builder paused: %s", exc)
            self.stop_event.wait(self.cfg.interval)
