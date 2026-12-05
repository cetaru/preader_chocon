#!/usr/bin/env bash
# Delete the oldest images when the disk fills up (see reader/plate_reader/cleanup.py).
# Meant to run from cron as root: it borrows the service's Environment= lines
# (camera/PocketBase passwords) so config.toml's "env:" references resolve,
# then runs the cleanup as the unprivileged "plate" user.
set -euo pipefail
# cron runs with a minimal PATH that lacks /usr/sbin (runuser, systemctl on some setups)
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

INSTALL_DIR="/opt/plate/reader"

while IFS= read -r kv; do
    export "$kv"
done < <(systemctl show plate_reader2.service -p Environment --value | xargs -n1)

cd "$INSTALL_DIR"
exec runuser -u plate --preserve-environment -- \
    "$INSTALL_DIR/venv/bin/python" -m plate_reader --cleanup "$@"
