"""One-shot script: create the plate_reads collection in PocketBase.

Usage:
    python setup_collection.py [--config config.toml]

Uses the pocketbase credentials from config.toml (must be a superuser).
Idempotent: skips creation if the collection already exists.
"""

import argparse
import sys

import requests

sys.path.insert(0, ".")
from plate_reader.config import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="Path to config.toml")
    args = parser.parse_args()

    cfg = load_config(args.config).pocketbase
    if not cfg.identity:
        sys.exit("PocketBase identity/password required in config.toml")

    resp = requests.post(
        f"{cfg.url}/api/collections/{cfg.auth_collection}/auth-with-password",
        json={"identity": cfg.identity, "password": cfg.password},
        timeout=10,
    )
    resp.raise_for_status()
    token = resp.json()["token"]
    headers = {"Authorization": token}

    existing = requests.get(
        f"{cfg.url}/api/collections/{cfg.collection}", headers=headers, timeout=10
    )
    if existing.status_code == 200:
        print(f"Collection '{cfg.collection}' already exists, nothing to do")
        return

    # created/updated autodate fields included explicitly (PB >= 0.23 requires them
    # in the schema; never remove them).
    schema = {
        "name": cfg.collection,
        "type": "base",
        "fields": [
            {"name": "plate", "type": "text", "required": True},
            {"name": "confidence", "type": "number"},
            {"name": "valid", "type": "bool"},
            {"name": "camera", "type": "text"},
            {"name": "event_type", "type": "text"},
            {
                "name": "photo",
                "type": "file",
                "maxSelect": 1,
                "maxSize": 5242880,
                "mimeTypes": ["image/jpeg", "image/png"],
            },
            {"name": "created", "type": "autodate", "onCreate": True},
            {"name": "updated", "type": "autodate", "onCreate": True, "onUpdate": True},
        ],
        "indexes": [
            f"CREATE INDEX idx_{cfg.collection}_plate ON {cfg.collection} (plate)",
            f"CREATE INDEX idx_{cfg.collection}_camera ON {cfg.collection} (camera)",
        ],
    }
    resp = requests.post(
        f"{cfg.url}/api/collections", json=schema, headers=headers, timeout=10
    )
    if resp.status_code >= 400:
        sys.exit(f"Failed to create collection: {resp.status_code} {resp.text}")
    print(f"Collection '{cfg.collection}' created")


if __name__ == "__main__":
    main()
