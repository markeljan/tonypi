#!/usr/bin/env bash
# On the robot, as pi: bring Tony to the newest version and start him again. It restarts his body program, so his human
# has said yes, and whatever he is doing is over: nobody catches him meanwhile.
#
#   tools/update.sh [branch or commit]      default: main. It ends with a check of every part and how to go back.
#
# New packages from apt and Homebridge are a matter for provision/provision.sh. From another computer, also when he does
# not have this file yet:  ssh pi@tonypi.local bash -s < tools/update.sh
set -euo pipefail

told= # he will say how it went
running() { systemctl is-active -q "$1"; }

main() {
  cd "${TONYPI_REPO:-/home/pi/tonypi}"
  local want=${1:-main} before own loose= unit script to voice= parts=() well=0 files=provision/files
  before=$(git rev-parse --short HEAD)

  if grep -qs tonypi-voice /proc/self/cgroup; then # his own brain runs this, and it would end with the voice below
    exec sudo systemd-run --collect --unit=tonypi-update --uid=pi --setenv=TONYPI_TELL=1 "$PWD/tools/update.sh" "$want"
  fi
  if [[ ${TONYPI_TELL:-} ]]; then # his human asked him for it, so he says how it went
    trap '[[ $told ]] || .venv/bin/python -m tonypi.core.bus warn "My update broke off, and I go on as I was." update' EXIT
  fi
  if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "Somebody changed files here. Commit them on a branch first:"
    git status --short --untracked-files=no
    exit 1
  fi
  .venv/bin/python - <<'PY'
import sys

from tonypi.tonyd.client import TonydClient, TonydError

try:
    s = TonydClient().state()
except TonydError:
    sys.exit()  # his body program is not running, so there is nothing to interrupt
if s["busy"] or s["torque_on"]:
    sys.exit("Not now: he is moving or his motors are on.")
PY

  git fetch -q origin
  if [[ -n $(git log --oneline HEAD --not --branches --remotes) ]]; then # he has changed his own code while he was on no branch
    loose=own/$before
    git branch "$loose"
  fi
  if git show-ref -q --verify "refs/remotes/origin/$want"; then
    git switch -q "$want"
    if [[ $loose ]] && git merge -q --ff-only "$loose" 2> /dev/null; then # as if he had been on this one
      git branch -q -D "$loose"
      loose=
    fi
    if ! git merge -q --ff-only "origin/$want" 2> /dev/null; then # he has changed his own code (skill self-upgrade)
      own=$(git rev-parse --short HEAD)
      if git rebase -q "origin/$want" &> /dev/null; then
        echo "His own changes, on top of the new version:"
      else
        git rebase --abort
        git branch -f "own/$own"
        git reset -q --hard "origin/$want"
        echo "His own changes do not fit the new version. They wait on the branch own/$own:"
      fi
      git log --oneline "origin/$want..$own"
    fi
  else
    git switch -q --detach "$want"
  fi
  if [[ $loose ]]; then
    echo "His own changes wait on the branch $loose:"
    git log --oneline "$loose" --not --remotes
  fi
  uv sync -q --all-extras
  .venv/bin/tonypi-sim install > /dev/null || echo "the simulator's model was not updated (network?)"

  for unit in provision/systemd/*.service; do
    to=${TONYPI_UNITS:-/etc/systemd/system}/${unit##*/}
    if [[ -L $to ]]; then
      echo "stays masked: ${unit##*/}"
    elif ! cmp -s "$unit" "$to"; then
      sudo install -m 0644 "$unit" "$to"
      echo "new: ${unit##*/}"
    fi
  done
  sudo systemctl daemon-reload
  for script in bootcheck net-check; do # the ones he has; a new one is installed by hand or by provision.sh
    to=${TONYPI_LIB:-/usr/local/lib/tonypi}/$script
    if [[ -f $to && -f $files/tonypi-$script ]] && ! cmp -s "$files/tonypi-$script" "$to"; then
      sudo install -m 0755 "$files/tonypi-$script" "$to"
      echo "new: $to"
    fi
  done
  sudo systemctl try-restart tonypi-net # the keeper of his network port, where the owner has allowed it
  for unit in tonypi-tonyd tonypi-lab tonypi-dream tonypi-mcp; do
    if [[ -f provision/systemd/$unit.service ]]; then
      parts+=("$unit")
    elif running "$unit"; then # on the way back to a version that is older than this part of him
      sudo systemctl disable -q --now "$unit"
      echo "off: $unit, which this version does not have"
    fi
  done
  sudo systemctl enable -q "${parts[@]}"
  sync # he may be switched off at any moment, and the new files are only in memory until now
  if ! git diff --quiet "$before" HEAD -- provision ":!provision/systemd" ":!$files/codex-live.config.toml" \
      ":!$files/tonypi-bootcheck" ":!$files/tonypi-net-check"; then
    echo "provision/ has more news than this script installs: git diff $before HEAD -- provision"
  fi

  if running tonypi-voice; then # when he was muted on purpose he stays muted
    voice=on
    sudo systemctl stop tonypi-voice
  fi
  to=~/.config/tonypi/codex-live/config.toml # the settings of his deep mind, which it reads when the voice starts
  if [[ -f $to ]] && ! cmp -s "$files/codex-live.config.toml" "$to"; then
    install -b -m 0600 "$files/codex-live.config.toml" "$to"
    echo "new: $to (the old one: $to~)"
  fi
  sudo systemctl reset-failed "${parts[@]}" || true # one that failed again and again and gave up gets a new chance
  sudo systemctl restart tonypi-tonyd
  sudo systemctl restart "${parts[@]:1}"
  if running tonypi-home; then sudo systemctl restart tonypi-home; fi
  if [[ $voice ]]; then sudo systemctl start tonypi-voice; fi

  echo "$before -> $(git rev-parse --short HEAD). To go back: tools/update.sh $before"
  told=1
  if [[ -f tools/health.py ]]; then
    .venv/bin/python tools/health.py --wait 90 ${TONYPI_TELL:+--tell} || well=1
    .venv/bin/tony models || true # which model does which job, and what each one lacks
  fi
  sync # what Python compiled when he started
  return $well
}

main "$@" < /dev/null
