#!/usr/bin/env bash
# Creates a private backup of everything that is NOT in the git repository:
# config.toml, data/ (token + login hash), systemd units of the configured
# services and a list of the installed model files.
#
#   sudo scripts/backup_config.sh /path/to/backup/dir
#
# The archive contains credentials - store it privately, never commit it.
set -euo pipefail

HOME_DIR="${ONEGPU_HOME:-/opt/onegpu}"
OUT="${1:?usage: $0 /path/to/backup/dir}"
MODELS="${ONEGPU_MODELS:-/opt/comfyui/storage-models/models}"
mkdir -p "$OUT"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

cp "$HOME_DIR/config.toml" "$TMP/"
cp -r "$HOME_DIR/data" "$TMP/data"
rm -f "$TMP/data/video_mode.flag"

mkdir -p "$TMP/systemd"
cp /etc/systemd/system/onegpu.service "$TMP/systemd/" 2>/dev/null || true
for unit in $(grep -E '^\s*service\s*=' "$HOME_DIR/config.toml" | sed -E 's/.*"(.*)".*/\1/'); do
  f=$(systemctl show -p FragmentPath --value "$unit" 2>/dev/null || true)
  [ -n "$f" ] && [ -f "$f" ] && cp "$f" "$TMP/systemd/"
done

if [ -d "$MODELS" ]; then
  (cd "$MODELS" && find . -type f \( -name '*.safetensors' -o -name '*.gguf' \) -printf '%s\t%p\n' | sort -k2) > "$TMP/models.txt"
fi
docker inspect comfyui > "$TMP/comfyui-container.json" 2>/dev/null || true

ARCHIVE="$OUT/onegpu-backup-$(date +%Y%m%d-%H%M).tar.gz"
tar -czf "$ARCHIVE" -C "$TMP" .
chmod 600 "$ARCHIVE"
echo "$ARCHIVE"
