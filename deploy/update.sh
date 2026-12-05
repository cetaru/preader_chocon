#!/usr/bin/env bash
# Update the installed plate reader from this repo clone.
# Run as root from the repo root: sudo bash deploy/update.sh
set -euo pipefail

INSTALL_DIR="/opt/plate"

if [ ! -d "$INSTALL_DIR/reader" ]; then
    echo "ERROR: $INSTALL_DIR/reader not found — run deploy/install.sh first." >&2
    exit 1
fi

git pull --ff-only

cp -r reader/plate_reader "$INSTALL_DIR/reader/"
cp -r reader/tools "$INSTALL_DIR/reader/" 2>/dev/null || true
cp reader/requirements.txt reader/config.example.toml reader/setup_collection.py "$INSTALL_DIR/reader/"
[ -d pb/pb_migrations ] && cp -r pb/pb_migrations "$INSTALL_DIR/pb/"
[ -d pb/pb_public ] && cp -r pb/pb_public "$INSTALL_DIR/pb/"

# Disk cleanup job (hourly cron; deletes the oldest images when the disk fills up)
install -m 755 deploy/cleanup.sh "$INSTALL_DIR/reader/cleanup.sh"
install -m 644 deploy/plate-cleanup.cron /etc/cron.d/plate-cleanup

# Install any new dependencies (no-op if unchanged)
"$INSTALL_DIR/reader/venv/bin/pip" install -q -r "$INSTALL_DIR/reader/requirements.txt"

# Refresh systemd units, preserving locally edited Environment= lines
for unit in deploy/plate_reader2.service deploy/pocketbase2.service; do
    name=$(basename "$unit")
    if [ -f "/etc/systemd/system/$name" ] && ! cmp -s "$unit" "/etc/systemd/system/$name"; then
        echo ">> $name differs from repo version (local edits?); NOT overwriting."
        echo "   Compare with: diff $unit /etc/systemd/system/$name"
    elif [ ! -f "/etc/systemd/system/$name" ]; then
        cp "$unit" "/etc/systemd/system/$name"
    fi
done

chown -R plate:plate "$INSTALL_DIR"
systemctl daemon-reload
systemctl restart plate_reader2.service

echo
echo "Updated. Check with:"
echo "  systemctl status plate_reader2 --no-pager"
echo "  journalctl -u plate_reader2 -n 20 --no-pager"
echo "  curl -s http://localhost:8081/cameras"
echo
echo "NOTE: config.toml is never touched — add new sections manually"
echo "(compare with reader/config.example.toml)."
