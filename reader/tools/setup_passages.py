"""One-shot, idempotent: prepare the local PocketBase for passages.

- creates the `passages` collection (one row per vehicle passing the gate,
  merging the reads of both cameras);
- adds `height`, `direction` and `passage` to `plate_reads`.

Usage (from the reader dir): python tools/setup_passages.py [--config config.toml]
Needs the superuser credentials of [pocketbase] in config.toml.
"""

import argparse
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plate_reader.config import load_config  # noqa: E402

PASSAGE_FIELDS = [
    {"name": "plate", "type": "text", "required": True, "max": 10},
    {"name": "valid", "type": "bool"},
    {"name": "confidence", "type": "number"},
    {"name": "direction", "type": "text", "max": 20},   # entra / sale / "" (unknown)
    {"name": "first_seen", "type": "date", "required": True},
    {"name": "last_seen", "type": "date", "required": True},
    {"name": "cameras", "type": "text", "max": 100},     # e.g. "cam-60,cam-50"
    {"name": "read_count", "type": "number"},
    {"name": "read_ids", "type": "json", "maxSize": 20000},
    {"name": "photo_read", "type": "text", "max": 20},  # id of the read holding the photo
    {"name": "created", "type": "autodate", "onCreate": True},
    {"name": "updated", "type": "autodate", "onCreate": True, "onUpdate": True},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config).pocketbase
    r = requests.post(f"{cfg.url}/api/collections/{cfg.auth_collection}/auth-with-password",
                      json={"identity": cfg.identity, "password": cfg.password}, timeout=10)
    r.raise_for_status()
    h = {"Authorization": r.json()["token"]}

    def get(name):
        resp = requests.get(f"{cfg.url}/api/collections/{name}", headers=h, timeout=10)
        return resp.json() if resp.status_code == 200 else None

    passages = get("passages")
    if not passages:
        resp = requests.post(f"{cfg.url}/api/collections", headers=h, timeout=10, json={
            "name": "passages", "type": "base", "fields": PASSAGE_FIELDS,
            "listRule": "", "viewRule": None,
            "indexes": [
                "CREATE INDEX idx_passages_plate ON passages (plate)",
                "CREATE INDEX idx_passages_first_seen ON passages (first_seen)",
            ],
        })
        if resp.status_code >= 400:
            sys.exit(f"create passages: {resp.status_code} {resp.text}")
        passages = resp.json()
        print("created collection passages")

    reads = get(cfg.collection)
    names = {f["name"] for f in reads["fields"]}
    extra = [f for f in (
        {"name": "height", "type": "number"},
        {"name": "direction", "type": "text", "max": 20},
        {"name": "passage", "type": "relation", "collectionId": passages["id"],
         "maxSelect": 1, "cascadeDelete": False},
    ) if f["name"] not in names]
    if extra:
        resp = requests.patch(f"{cfg.url}/api/collections/{reads['id']}", headers=h, timeout=10,
                              json={"fields": reads["fields"] + extra,
                                    "indexes": reads.get("indexes", []) + [
                                        f"CREATE INDEX idx_{cfg.collection}_passage ON {cfg.collection} (passage)"]})
        if resp.status_code >= 400:
            sys.exit(f"update {cfg.collection}: {resp.status_code} {resp.text}")
        print("added to", cfg.collection, ":", ", ".join(f["name"] for f in extra))
    print("ok")


if __name__ == "__main__":
    main()
