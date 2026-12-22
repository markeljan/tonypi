#!/usr/bin/env bash
# Homebridge, its Blink plugin and tonypi-home: Tony sees himself through the desk camera and uses the devices of the
# home (docs/HOME.md). Idempotent; run it again after an update, or from another checkout to run the service from there.
# As root: sudo /home/pi/tonypi/provision/homebridge.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
USER_NAME=$(stat -c %U "$REPO")
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
KEYRING=/usr/share/keyrings/homebridge.gpg
DROPIN=/etc/systemd/system/homebridge.service.d/tonypi.conf

log() { echo "[$(date '+%F %T')] $*"; }
as_user() { sudo -u "$USER_NAME" -H env PATH="$HOME_DIR/.local/bin:/usr/local/bin:/usr/bin:/bin" "$@"; }

if ! dpkg -s homebridge >/dev/null 2>&1; then
  log "homebridge, from its own Debian repository"
  curl -fsSL https://repo.homebridge.io/KEY.gpg | gpg --dearmor --yes -o "$KEYRING"
  echo "deb [signed-by=$KEYRING] https://repo.homebridge.io stable main" > /etc/apt/sources.list.d/homebridge.list
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get -y install homebridge
fi
if ! cmp -s "$REPO/provision/files/homebridge-tonypi.conf" "$DROPIN"; then
  log "homebridge: keep its plugins away from Tony's serial port, cameras, microphone and GPIO"
  install -D -m 0644 "$REPO/provision/files/homebridge-tonypi.conf" "$DROPIN"
  systemctl daemon-reload
  systemctl restart homebridge
fi
chmod 0750 /var/lib/homebridge  # its settings and their backups hold the owner's passwords in plain text

log "tonypi-home"
as_user uv sync --project "$REPO" --inexact --extra home  # inexact: the other extras' packages stay
as_user "$REPO/.venv/bin/tonypi-home" setup
sed "s|^ExecStart=/home/pi/tonypi/|ExecStart=$REPO/|" "$REPO/provision/systemd/tonypi-home.service" \
  > /etc/systemd/system/tonypi-home.service
ln -sf "$REPO/.venv/bin/tonypi-home" /usr/local/bin/tonypi-home
systemctl daemon-reload
systemctl enable tonypi-home
systemctl restart tonypi-home
