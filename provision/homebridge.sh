#!/usr/bin/env bash
# Homebridge on the Pi: Tony sees himself through the desk camera and uses the devices of the home (docs/HOME.md).
# Idempotent. Run as root (provision.sh does): sudo /home/pi/tonypi/provision/homebridge.sh
set -euo pipefail

USER_NAME=pi
REPO=/home/$USER_NAME/tonypi
KEYRING=/usr/share/keyrings/homebridge.gpg
DROPIN=/etc/systemd/system/homebridge.service.d/tonypi.conf

if ! dpkg -s homebridge >/dev/null 2>&1; then
  curl -fsSL https://repo.homebridge.io/KEY.gpg | gpg --dearmor --yes -o "$KEYRING"
  echo "deb [signed-by=$KEYRING] https://repo.homebridge.io stable main" > /etc/apt/sources.list.d/homebridge.list
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get -y install homebridge
fi

if ! cmp -s "$REPO/provision/files/homebridge-tonypi.conf" "$DROPIN"; then
  install -D -m 0644 "$REPO/provision/files/homebridge-tonypi.conf" "$DROPIN"
  systemctl daemon-reload
  systemctl restart homebridge
fi
chmod 0750 /var/lib/homebridge  # its settings and their backups hold the owner's passwords in plain text

sudo -u "$USER_NAME" -H "$REPO/.venv/bin/tonypi-home" setup
