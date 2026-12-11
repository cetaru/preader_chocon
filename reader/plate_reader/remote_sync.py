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


class RemoteSync:
    def __init__(self, cfg, local_store, state_path: Path, stop_event):
        self.cfg = cfg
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
        data = {
            "plate": record["plate"],
            "confidence": record.get("confidence", 0),
            "valid": "true" if record.get("valid") else "false",
            "camera": record.get("camera", ""),
            "event_type": record.get("event_type", ""),
            "site": self.cfg.site,
            "captured_at": record["created"],
            "source_id": record["id"],
        }
        for attempt in (1, 2):
            token = self._auth()
            data["reader"] = self._reader_id
            files = {"photo": ("photo.jpg", photo, "image/jpeg")} if photo else None
            resp = requests.post(
                f"{self.cfg.url}/api/collections/{self.cfg.collection}/records",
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
            "GET", f"/api/collections/{self.local.config.collection}/records", params=params)
        return data.get("items", [])

    def _local_photo(self, record: dict) -> "bytes | None":
        if not self.cfg.photos or not record.get("photo"):
            return None
        token = self.local._authenticate()
        resp = requests.get(
            f"{self.local.config.url}/api/files/{record['collectionId']}/{record['id']}/{record['photo']}",
            headers={"Authorization": token} if token else {}, timeout=30,
        )
        return resp.content if resp.ok else None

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
                log.info("Remote %s: %s %s (%s)", result, rec["plate"], rec["camera"], rec["created"])
        return processed

    def run(self):
        log.info("Remote sync to %s (site=%s) every %.0fs", self.cfg.url, self.cfg.site, self.cfg.interval)
        while not self.stop_event.is_set():
            try:
                self.sync_once()
            except (requests.RequestException, OSError, KeyError) as exc:
                log.warning("Remote sync paused: %s", exc)
            self.stop_event.wait(self.cfg.interval)
