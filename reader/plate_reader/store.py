"""PocketBase storage with a disk-backed offline queue.

Records go to the configured collection via the REST API. If PocketBase is
unreachable, the record (JSON + JPEG) is written to the queue directory and
retried periodically by the service.
"""

import json
import logging
import time
import uuid
from pathlib import Path

import requests

log = logging.getLogger(__name__)

TOKEN_TTL = 60 * 60  # re-authenticate after an hour


class PocketBaseStore:
    def __init__(self, config, queue_dir: Path):
        self.config = config
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self._token = ""
        self._token_time = 0.0

    # -- auth -----------------------------------------------------------

    def _authenticate(self) -> str:
        if self._token and (time.monotonic() - self._token_time) < TOKEN_TTL:
            return self._token
        cfg = self.config
        if not cfg.identity:
            return ""  # collection allows public create
        resp = requests.post(
            f"{cfg.url}/api/collections/{cfg.auth_collection}/auth-with-password",
            json={"identity": cfg.identity, "password": cfg.password},
            timeout=10,
        )
        resp.raise_for_status()
        self._token = resp.json()["token"]
        self._token_time = time.monotonic()
        return self._token

    # -- saving ---------------------------------------------------------

    def save(self, record: dict, photo: "bytes | None") -> bool:
        """Save a record; on failure, enqueue it on disk. Returns True if stored online."""
        try:
            self._post_record(record, photo)
            return True
        except (requests.RequestException, OSError) as exc:
            log.warning("PocketBase unavailable (%s), queueing record", exc)
            self._enqueue(record, photo)
            return False

    def _post_record(self, record: dict, photo: "bytes | None"):
        token = self._authenticate()
        headers = {"Authorization": token} if token else {}
        files = None
        if photo:
            files = {"photo": ("snapshot.jpg", photo, "image/jpeg")}
        resp = requests.post(
            f"{self.config.url}/api/collections/{self.config.collection}/records",
            data=record,
            files=files,
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 401 and self._token:
            # Token may have been invalidated server-side; retry once fresh.
            self._token = ""
            return self._post_record(record, photo)
        resp.raise_for_status()
        log.info("Stored plate read %s (id=%s)", record.get("plate"), resp.json().get("id"))

    # -- reading ----------------------------------------------------------

    def list_latest(self, limit: int = 10, valid_only: bool = False) -> list:
        """Return the newest plate_reads records (newest first) as PocketBase dicts."""
        params = {"sort": "-created", "perPage": limit, "page": 1, "skipTotal": 1}
        if valid_only:
            params["filter"] = "valid=true"
        for attempt in (1, 2):
            token = self._authenticate()
            resp = requests.get(
                f"{self.config.url}/api/collections/{self.config.collection}/records",
                params=params,
                headers={"Authorization": token} if token else {},
                timeout=10,
            )
            if resp.status_code == 401 and self._token and attempt == 1:
                self._token = ""  # stale token; re-authenticate once
                continue
            resp.raise_for_status()
            return resp.json().get("items", [])

    # -- photo cleanup ----------------------------------------------------

    def _api(self, method: str, path: str, **kwargs) -> dict:
        """Authenticated PocketBase call, retrying once on a stale token."""
        for attempt in (1, 2):
            token = self._authenticate()
            resp = requests.request(
                method, f"{self.config.url}{path}",
                headers={"Authorization": token} if token else {},
                timeout=15, **kwargs,
            )
            if resp.status_code == 401 and self._token and attempt == 1:
                self._token = ""
                continue
            resp.raise_for_status()
            return resp.json() if resp.content else {}

    def list_with_photo(self, limit: int, oldest_first: bool) -> list:
        """Records that still have a photo: id, created and photo file name."""
        data = self._api(
            "GET", f"/api/collections/{self.config.collection}/records",
            params={
                "sort": "created" if oldest_first else "-created",
                "perPage": limit, "page": 1, "skipTotal": 1,
                "filter": 'photo != ""', "fields": "id,collectionId,created,photo",
            },
        )
        return data.get("items", [])

    def clear_photo(self, record_id: str):
        """Delete a record's photo file but keep the record (plate, camera, ...)."""
        self._api("PATCH", f"/api/collections/{self.config.collection}/records/{record_id}",
                  json={"photo": ""})

    # -- offline queue ----------------------------------------------------

    def _enqueue(self, record: dict, photo: "bytes | None"):
        name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        (self.queue_dir / f"{name}.json").write_text(json.dumps(record))
        if photo:
            (self.queue_dir / f"{name}.jpg").write_bytes(photo)

    def retry_queue(self):
        """Try to flush queued records. Stops at the first failure."""
        for json_path in sorted(self.queue_dir.glob("*.json")):
            jpg_path = json_path.with_suffix(".jpg")
            try:
                record = json.loads(json_path.read_text())
                photo = jpg_path.read_bytes() if jpg_path.exists() else None
            except (OSError, json.JSONDecodeError) as exc:
                log.error("Corrupt queue entry %s (%s), removing", json_path.name, exc)
                json_path.unlink(missing_ok=True)
                jpg_path.unlink(missing_ok=True)
                continue
            try:
                self._post_record(record, photo)
            except (requests.RequestException, OSError):
                return  # still offline; keep the rest for later
            json_path.unlink(missing_ok=True)
            jpg_path.unlink(missing_ok=True)
            log.info("Flushed queued record %s", json_path.name)
