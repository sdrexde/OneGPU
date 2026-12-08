#!/usr/bin/env bash
# Installs OneGPU to /opt/onegpu as a systemd service.
#
#   sudo deploy/install.sh                 # from a clone of the repository
#
# Re-running is safe: code and venv are updated, config.toml and data/ are kept.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${ONEGPU_HOME:-/opt/onegpu}"

[ "$(id -u)" = 0 ] || { echo "please run as root (sudo)"; exit 1; }
command -v python3 >/dev/null || { echo "python3 (>= 3.11) is required"; exit 1; }

mkdir -p "$DEST"
if [ "$SRC" != "$DEST" ]; then
  cp -r "$SRC/onegpu" "$SRC/scripts" "$SRC/deploy" "$SRC/requirements.txt" "$SRC/config.example.toml" "$DEST/"
fi
cd "$DEST"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
  echo ">> created $DEST/config.toml - edit it (paths, services), then: systemctl restart onegpu"
fi
mkdir -p data && chmod 700 data

sed "s#/opt/onegpu#$DEST#g" deploy/onegpu.service > /etc/systemd/system/onegpu.service
systemctl daemon-reload
systemctl enable --now onegpu
sleep 2
systemctl --no-pager --lines=5 status onegpu || true

echo
echo "Dashboard login:  $(cat data/initial_password.txt 2>/dev/null || echo '(unchanged - existing data/credentials.json)')"
echo "API/MCP token:    $DEST/data/token"
