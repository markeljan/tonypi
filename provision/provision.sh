#!/usr/bin/env bash
# TonyPi first-boot provisioning for Raspberry Pi OS Lite 64-bit (trixie). Idempotent: safe to re-run.
# Runs as root (tonypi-provision.service on first boot, or: sudo /home/pi/tonypi/provision/provision.sh).
# Log: /var/log/tonypi-provision.log
set -uo pipefail   # no -e: one failed step must not block the rest; steps are stamped only on success

USER_NAME=pi
HOME_DIR=/home/$USER_NAME
REPO=$HOME_DIR/tonypi
SEED=/opt/tonypi-seed
MODELS=$HOME_DIR/models
LLAMA_SRC=$HOME_DIR/src/llama.cpp
STAMP_DIR=/var/lib/tonypi
mkdir -p "$STAMP_DIR"

log() { echo "[$(date '+%F %T')] $*"; }
as_user() { sudo -u "$USER_NAME" -H env PATH="$HOME_DIR/.local/bin:/usr/local/bin:/usr/bin:/bin" "$@"; }
step_done() { [[ -f $STAMP_DIR/$1.done ]]; }
mark() { touch "$STAMP_DIR/$1.done"; }

# ---------------------------------------------------------------------------
log "repo"
if [[ ! -d $REPO && -d $SEED ]]; then
  cp -a "$SEED" "$REPO"
fi
chown -R "$USER_NAME:$USER_NAME" "$REPO"

# ---------------------------------------------------------------------------
log "wait for network"
for _ in $(seq 1 60); do
  if curl -fsI --max-time 5 https://deb.debian.org >/dev/null 2>&1; then break; fi
  sleep 5
done

# ---------------------------------------------------------------------------
if ! step_done apt; then
  log "apt packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get -y full-upgrade
  PKGS=(git curl ca-certificates jq tmux htop rsync unzip bzip2
    build-essential cmake ninja-build pkg-config ccache libssl-dev
    python3-dev python3-venv
    i2c-tools v4l-utils alsa-utils libasound2-dev libportaudio2 portaudio19-dev
    libsndfile1 ffmpeg espeak-ng
    python3-lgpio python3-libgpiod)
  if ! apt-get -y install "${PKGS[@]}"; then
    for p in "${PKGS[@]}"; do apt-get -y install "$p" || log "  apt: could not install $p"; done
  fi
  apt-get -y autoremove
  command -v cmake >/dev/null && mark apt
fi

# ---------------------------------------------------------------------------
log "user groups, udev, journald, boot config"
for g in dialout gpio i2c spi video audio input render plugdev; do
  getent group "$g" >/dev/null && usermod -aG "$g" "$USER_NAME"
done
install -m 0644 "$REPO/provision/files/99-tonypi.rules" /etc/udev/rules.d/99-tonypi.rules
udevadm control --reload-rules && udevadm trigger || true

mkdir -p /etc/systemd/journald.conf.d
# persistent: a freeze leaves logs behind (2026-10-29), all but its last minute (by default the last five are lost)
printf '[Journal]\nStorage=persistent\nSystemMaxUse=200M\nRuntimeMaxUse=64M\nSyncIntervalSec=1m\n' > /etc/systemd/journald.conf.d/tonypi.conf
systemctl restart systemd-journald || true

log "earlyoom (kill optional jobs before RAM runs out; robot core protected)"
dpkg -s earlyoom >/dev/null 2>&1 || apt-get -y install earlyoom || log "  apt: could not install earlyoom"
install -m 0644 "$REPO/provision/files/earlyoom.default" /etc/default/earlyoom
systemctl enable earlyoom >/dev/null 2>&1 && systemctl restart earlyoom || true

log "watchdog (reboot by itself when userspace hangs) + crash check"
dpkg -s watchdog >/dev/null 2>&1 || apt-get -y install watchdog || log "  apt: could not install watchdog"
install -d /usr/local/lib/tonypi /etc/systemd/system.conf.d
install -m 0755 "$REPO/provision/files/tonypi-health-check" /usr/local/lib/tonypi/health-check
install -m 0755 "$REPO/provision/files/tonypi-bootcheck" /usr/local/lib/tonypi/bootcheck
install -m 0755 "$REPO/provision/files/tonypi-net-check" /usr/local/lib/tonypi/net-check
install -m 0644 "$REPO/provision/files/watchdog.conf" /etc/watchdog.conf
install -m 0644 "$REPO/provision/files/tonypi-watchdog.conf" /etc/systemd/system.conf.d/tonypi-watchdog.conf
systemctl daemon-reexec   # systemd lets go of /dev/watchdog (RuntimeWatchdogSec=off) so the daemon can own it
systemctl enable watchdog >/dev/null 2>&1 && systemctl restart watchdog || true
mkdir -p /var/lib/tonypi
[[ -e /var/lib/tonypi/clean-shutdown ]] || date -Is > /var/lib/tonypi/clean-shutdown  # provisioning isn't a crash
# memory pressure stats (/proc/pressure) for diagnosing hangs; takes effect on the next boot
CMDLINE=/boot/firmware/cmdline.txt
grep -qw 'psi=1' "$CMDLINE" || sed -i '1 s/$/ psi=1/' "$CMDLINE"

CFG=/boot/firmware/config.txt
add_cfg() { grep -qxF "$1" "$CFG" || echo "$1" >> "$CFG"; }
add_cfg "dtparam=uart0=on"
add_cfg "dtparam=i2c_arm=on"
add_cfg "usb_max_current_enable=1"
# the controller UART must never carry a login console
sed -i -E 's/console=(serial0|ttyAMA0),[0-9]+ ?//g' /boot/firmware/cmdline.txt
systemctl disable --now serial-getty@ttyAMA0.service 2>/dev/null || true
grep -qxF i2c-dev /etc/modules || echo i2c-dev >> /etc/modules
modprobe i2c-dev && udevadm trigger --subsystem-match=i2c-dev --action=add || true   # usable now, not only after reboot

# ---------------------------------------------------------------------------
if ! step_done uv; then
  log "uv"
  as_user sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh' && mark uv
fi
# on PATH for non-login shells and services too, not only via ~/.profile
for b in uv uvx; do
  [[ -x $HOME_DIR/.local/bin/$b ]] && ln -sf "$HOME_DIR/.local/bin/$b" /usr/local/bin/$b
done

# ---------------------------------------------------------------------------
if ! step_done llama; then
  log "llama.cpp (native build)"
  as_user mkdir -p "$HOME_DIR/src"
  if [[ ! -d $LLAMA_SRC ]]; then
    as_user git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
  else
    as_user git -C "$LLAMA_SRC" pull --ff-only || true
  fi
  as_user cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CPU_KLEIDIAI=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
  as_user cmake --build "$LLAMA_SRC/build" -j4 --target llama-server llama-cli llama-bench llama-mtmd-cli
  as_user cmake --build "$LLAMA_SRC/build" -j4 --target llama-tts || log "  llama-tts target not available"
  for b in llama-server llama-cli llama-bench llama-mtmd-cli llama-tts; do
    [[ -x $LLAMA_SRC/build/bin/$b ]] && ln -sf "$LLAMA_SRC/build/bin/$b" /usr/local/bin/$b
  done
  if [[ -x /usr/local/bin/llama-server ]]; then mark llama; else log "  llama.cpp build FAILED"; fi
fi

# ---------------------------------------------------------------------------
log "models"
as_user mkdir -p "$MODELS"
# name|url  (public Hugging Face files; re-runs skip finished downloads)
while IFS='|' read -r name url; do
  [[ -z $name || $name == \#* ]] && continue
  if [[ ! -s $MODELS/$name ]]; then
    log "  downloading $name"
    as_user curl -fL --retry 5 -C - -o "$MODELS/$name.part" "$url" && as_user mv "$MODELS/$name.part" "$MODELS/$name"
  fi
done < "$REPO/provision/models.txt"
for t in "$MODELS"/*.tar.bz2; do
  [[ -e $t && ! -d ${t%.tar.bz2} ]] && as_user tar -xjf "$t" -C "$MODELS"
done

# ---------------------------------------------------------------------------
log "python env (agent, voice, vision, gemini>=3.2.0, mujoco>=4.0.1 + mink>=1.4.0)"
as_user bash -c "cd '$REPO' && uv sync --extra agent --extra voice --extra vision --extra gemini --extra simulation --extra lab --extra home" || \
  log "  uv sync failed (fix and re-run)"
# MuJoCo model for the simulator and the Motion Lab (pinned PAB47/TonyPi checkout; refuses to touch a modified one)
as_user bash -c "cd '$REPO' && .venv/bin/tonypi-sim install" || log "  tonypi-sim install failed (network?); the lab needs it"

# The deep half of his mind on the owner's ChatGPT plan. Claude Code needs no step: the lab extra brings it.
if [[ ! -x $HOME_DIR/.local/bin/codex ]]; then
  log "codex"
  as_user sh -c 'curl -fsSL https://chatgpt.com/codex/install.sh | sh' || log "  codex install failed (network?); re-run"
fi

# Keys stay out of Git: $REPO/.env, or Google's in /etc/tonypi/gemini.env
install -d -m 0750 -o root -g "$USER_NAME" /etc/tonypi
[[ -f $REPO/.env || -f /etc/tonypi/gemini.env ]] || \
  log "no keys yet: copy .env.example to $REPO/.env (chmod 600), fill in what you have, restart tonypi-voice, see: tony models"

# ---------------------------------------------------------------------------
# Explicit owner source only: never download/redistribute factory recordings for the user.
if [[ -n ${TONYPI_FACTORY_SOURCE:-} ]]; then
  as_user python3 "$REPO/tools/import_factory_motions.py" "$TONYPI_FACTORY_SOURCE" || \
    log "  factory import incomplete; review docs/FACTORY_MOTIONS.md before motion use"
else
  log "Factory motions: import your own SD/image/official actions per docs/FACTORY_MOTIONS.md"
fi

# ---------------------------------------------------------------------------
log "systemd units"
for unit in "$REPO"/provision/systemd/*.service; do
  [[ -e $unit ]] || continue
  install -m 0644 "$unit" /etc/systemd/system/
done
# retired 2026-10-30 with the bake-off harnesses (branches deprecated/harness-*): drop old installed copies
for u in tonypi-brain@.service tonypi-switch@.service; do
  [[ -f /etc/systemd/system/$u ]] && { systemctl stop "${u%@.service}@*" 2>/dev/null; rm -f "/etc/systemd/system/$u"; }
done
systemctl daemon-reload
for b in tony tonypi-chat; do ln -sf "$REPO/.venv/bin/$b" /usr/local/bin/$b; done
# USB mic gain to max (default ~82%): the robot's mic is weak at a distance (tonypi-voice sets its own: voice/audio.py)
amixer -c 0 -q cset name='Mic Capture Volume' 496 && alsactl store || log "  could not set mic gain"
log "homebridge and tonypi-home (the desk camera and the home's devices)"
"$REPO/provision/homebridge.sh" || log "  not finished (network?); re-run: sudo $REPO/provision/homebridge.sh"
for u in tonypi-tonyd.service tonypi-mcp.service tonypi-bootcheck.service tonypi-lab.service tonypi-dream.service \
         tonypi-net.service; do
  [[ -f /etc/systemd/system/$u ]] && systemctl enable --now "$u" || true
done
# local models (owner, 2026-12-09): off by default, so llama-server (~3 GB) runs only when they are allowed
# (`tonypi-models set on|fallback --apply`; tonypi-agent also pulls it in when started)
lm_mode=$(as_user "$REPO/.venv/bin/python" -c 'from tonypi import local_models; print(local_models.mode())' 2>/dev/null || echo off)
if [[ $lm_mode == off ]]; then
  systemctl disable --now tonypi-llm.service >/dev/null 2>&1 || true
else
  [[ -f /etc/systemd/system/tonypi-llm.service ]] && systemctl enable --now tonypi-llm.service || true
fi
# live mode (tonypi-voice) is Tony's brain at boot; tonypi-agent (offline LFM3) stays installed as the fallback that
# "switch to local" starts. They conflict, so starting the voice stops a running agent.
systemctl disable tonypi-agent.service >/dev/null 2>&1 || true
[[ -f /etc/systemd/system/tonypi-voice.service ]] && systemctl enable --now tonypi-voice.service || true

if [[ -f $STAMP_DIR/apt.done && -f $STAMP_DIR/uv.done && -f $STAMP_DIR/llama.done ]]; then
  touch "$STAMP_DIR/provisioned"
  log "provisioning complete"
else
  log "provisioning INCOMPLETE — see above; re-run: sudo $REPO/provision/provision.sh"
fi
