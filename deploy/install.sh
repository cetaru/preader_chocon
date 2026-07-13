#!/usr/bin/env bash
# Install the plate reader stack on a Raspberry Pi 4 (Raspberry Pi OS 64-bit).
# Run as root from the repo root: sudo bash deploy/install.sh
set -euo pipefail

PB_VERSION="0.39.6"
INSTALL_DIR="/opt/plate"

# onnxruntime only ships aarch64 wheels — a 32-bit OS will not work.
if [ "$(uname -m)" != "aarch64" ]; then
    echo "ERROR: 64-bit OS required (uname -m = $(uname -m), expected aarch64)." >&2
    echo "Reinstall Raspberry Pi OS 64-bit (Bookworm) and retry." >&2
    exit 1
fi

apt-get update
apt-get install -y python3-venv python3-dev libgl1 libglib2.0-0 unzip curl

id -u plate &>/dev/null || useradd --system --create-home --shell /usr/sbin/nologin plate

mkdir -p "$INSTALL_DIR"
cp -r reader "$INSTALL_DIR/"
mkdir -p "$INSTALL_DIR/pb"
# Migrations recreate the plate_reads collection automatically on first serve
[ -d pb/pb_migrations ] && cp -r pb/pb_migrations "$INSTALL_DIR/pb/"

# PocketBase arm64
if [ ! -x "$INSTALL_DIR/pb/pocketbase" ]; then
    curl -fL -o /tmp/pb.zip \
        "https://github.com/pocketbase/pocketbase/releases/download/v${PB_VERSION}/pocketbase_${PB_VERSION}_linux_arm64.zip"
    unzip -o /tmp/pb.zip -d "$INSTALL_DIR/pb" pocketbase
    rm /tmp/pb.zip
fi

# Python venv + dependencies (onnxruntime + opencv take a while on the Pi)
python3 -m venv "$INSTALL_DIR/reader/venv"
"$INSTALL_DIR/reader/venv/bin/pip" install --upgrade pip
"$INSTALL_DIR/reader/venv/bin/pip" install -r "$INSTALL_DIR/reader/requirements.txt"

if [ ! -f "$INSTALL_DIR/reader/config.toml" ]; then
    cp "$INSTALL_DIR/reader/config.example.toml" "$INSTALL_DIR/reader/config.toml"
    echo ">> Edit $INSTALL_DIR/reader/config.toml with camera and PocketBase credentials"
fi

chown -R plate:plate "$INSTALL_DIR"

# Pre-download ALPR models into the service user's cache so first boot is fast
sudo -u plate "$INSTALL_DIR/reader/venv/bin/python" - <<'EOF' || echo ">> Model pre-download failed (no internet?); they will download on first run"
from fast_alpr import ALPR
ALPR(detector_model="yolo-v9-t-384-license-plate-end2end",
     ocr_model="global-plates-mobile-vit-v2-model")
print("ALPR models cached")
EOF

cp deploy/pocketbase2.service deploy/plate_reader2.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now pocketbase2.service

cat <<'MSG'

Done. Next steps:
 1. Create the PocketBase superuser:
      sudo -u plate /opt/plate/pb/pocketbase superuser upsert pablo@telemaco.ar <password>
 2. Edit /opt/plate/reader/config.toml (camera passwords, PB password)
    and the Environment= lines in /etc/systemd/system/plate_reader2.service.
 3. Create the collection:
      cd /opt/plate/reader && sudo -u plate venv/bin/python setup_collection.py
 4. Discover real camera event types:
      sudo -u plate venv/bin/python -m plate_reader --log-events
    then adjust event_types/detection_targets in config.toml.
 5. Start the service:
      sudo systemctl enable --now plate_reader2.service
      journalctl -u plate_reader2 -f
MSG
