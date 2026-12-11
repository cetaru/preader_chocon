"""Copy plate reads from the local PocketBase to a remote one.

The local PocketBase stays the source of truth (it works without internet).
A background loop walks local records in creation order and posts each one
to the remote server, with `site`, `captured_at` (local creation time) and
`source_id` (local record id). The remote has a unique index on
(site, source_id), so a record that is already there is rejected and simply
counted as sent: retries after an outage and the initial backfill are safe.

Progress is kept in a small JSON state file (cursor = last created time).
"""

import json
import logging
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

PAGE_SIZE = 50


def fetch_photo(store, record: dict) -> "bytes | None":
    """Download a local record's photo, or None."""
    if not record.get("photo"):
        return None
    token = store._authenticate()
    resp = requests.get(
        f"{store.config.url}/api/files/{record['collectionId']}/{record['id']}/{record['photo']}",
        headers={"Authorization": token} if token else {}, timeout=30,
    )
    return resp.content if resp.ok else None


def _bool(value) -> str:
    return "true" if value else "false"


def plate_read_fields(rec: dict) -> dict:
    return {
        "plate": rec["plate"],
        "confidence": rec.get("confidence", 0),
        "valid": _bool(rec.get("valid")),
        "camera": rec.get("camera", ""),
        "event_type": rec.get("event_type", ""),
        "captured_at": rec["created"],
        "height": rec.get("height") or 0,
        "direction": rec.get("direction") or "",
    }


def passage_fields(rec: dict) -> dict:
    return {
        "plate": rec["plate"],
        "valid": _bool(rec.get("valid")),
        "confidence": rec.get("confidence", 0),
        "direction": rec.get("direction") or "",
        "first_seen": rec["first_seen"],
        "last_seen": rec["last_seen"],
        "cameras": rec.get("cameras", ""),
        "read_count": rec.get("read_count", 0),
        "read_ids": json.dumps(rec.get("read_ids") or []),
    }


class RemoteSync:
    def __init__(self, cfg, local_store, state_path: Path, stop_event,
                 local_collection: str = "", remote_collection: str = "", fields=None,
                 photo_getter=None):
        """`fields(record) -> dict` gives the remote fields of a local record
        (site, source_id and reader are added here); default: plate reads."""
        self.cfg = cfg
        self.local_collection = local_collection or local_store.config.collection
        self.remote_collection = remote_collection or cfg.collection
        self.fields = fields or plate_read_fields
        self.photo_getter = photo_getter or (lambda rec: fetch_photo(local_store, rec))
        self._last_error = ""
        self.local = local_store
        self.state_path = Path(state_path)
        self.stop_event = stop_event
        self._token = ""
        self._token_time = 0.0
        self._reader_id = ""

    # -- state --------------------------------------------------------------

    def _load_state(self) -> dict:
        try:
            return json.loads(self.state_path.read_text())
        except (OSError, json.JSONDecodeError):
            return {"cursor": self.cfg.since, "done": []}

    def _save_state(self, state: dict):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(self.state_path)

    # -- remote -------------------------------------------------------------

    def _auth(self) -> str:
        if self._token and time.monotonic() - self._token_time < 3600:
            return self._token
        resp = requests.post(
            f"{self.cfg.url}/api/collections/{self.cfg.auth_collection}/auth-with-password",
            json={"identity": self.cfg.identity, "password": self.cfg.password},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        self._token, self._token_time = data["token"], time.monotonic()
        self._reader_id = data["record"]["id"]
        return self._token

    def _post(self, record: dict, photo: "bytes | None") -> str:
        """Post one record. Returns "sent" or "exists"; raises on other errors."""
        data = dict(self.fields(record), site=self.cfg.site, source_id=record["id"])
        for attempt in (1, 2):
            token = self._auth()
            data["reader"] = self._reader_id
            files = {"photo": ("photo.jpg", photo, "image/jpeg")} if photo else None
            resp = requests.post(
                f"{self.cfg.url}/api/collections/{self.remote_collection}/records",
                data=data, files=files, headers={"Authorization": token}, timeout=30,
            )
            if resp.status_code == 401 and attempt == 1:
                self._token = ""
                continue
            if resp.status_code == 400 and "not_unique" in resp.text:
                return "exists"
            if resp.status_code >= 400:
                raise requests.HTTPError(f"{resp.status_code} {resp.text[:300]}")
            return "sent"

    # -- local --------------------------------------------------------------

    def _local_page(self, cursor: str) -> list:
        params = {"sort": "created,id", "perPage": PAGE_SIZE, "page": 1, "skipTotal": 1}
        if cursor:
            params["filter"] = f'created >= "{cursor}"'
        data = self.local._api(
            "GET", f"/api/collections/{self.local_collection}/records", params=params)
        return data.get("items", [])

    def _local_photo(self, record: dict) -> "bytes | None":
        return self.photo_getter(record) if self.cfg.photos else None

    # -- loop ---------------------------------------------------------------

    def sync_once(self) -> int:
        """Send pending records. Returns how many were processed."""
        state = self._load_state()
        processed = 0
        while not self.stop_event.is_set():
            items = [r for r in self._local_page(state["cursor"])
                     if not (r["created"] == state["cursor"] and r["id"] in state["done"])]
            if not items:
                break
            for rec in items:
                result = self._post(rec, self._local_photo(rec))
                if rec["created"] != state["cursor"]:
                    state["cursor"], state["done"] = rec["created"], []
                state["done"].append(rec["id"])
                self._save_state(state)
                processed += 1
                log.info("Remote %s %s: %s (%s)", self.remote_collection, result,
                         rec.get("plate"), rec["created"])
        return processed

    def run(self):
        log.info("Remote sync %s -> %s/%s (site=%s) every %.0fs", self.local_collection,
                 self.cfg.url, self.remote_collection, self.cfg.site, self.cfg.interval)
        while not self.stop_event.is_set():
            try:
                self.sync_once()
                self._last_error = ""
            except (requests.RequestException, OSError, KeyError) as exc:
                msg = str(exc)
                if msg != self._last_error:  # don't repeat the same error every pass
                    log.warning("Remote sync %s paused: %s", self.remote_collection, msg)
                self._last_error = msg
            self.stop_event.wait(self.cfg.interval)
