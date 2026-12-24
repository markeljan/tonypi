#!/usr/bin/env bash
# What the real Tony is to do next, a simulated one does first: the whole body program and the Motion Lab in a folder of
# their own, in a world like his, and then one tool after the other, called as it will be on him. None of it reaches the
# robot. It runs as long as the real thing and wants two processor cores, so not on the robot while he is awake.
#
#   tools/rehearse.sh "try_moves.py --careful walk_forward:2 turn_left:2" measure_body.py
#   WORLD="friction=2 ahead=10" tools/rehearse.sh "try_moves.py turn_left:2"   another floor or body (lab/worlds.py)
#   SHOVE=20 tools/rehearse.sh "try_moves.py walk_forward:4"                   after 20 s somebody pushes his back
#   HIS=folder tools/rehearse.sh try_moves.py                                  his stance.json and lab/*.json from there
set -euo pipefail
cd "$(dirname "$0")/.."

# as his twin saw him on 2026-12-23
world=${WORLD:-soft=0.95 ahead=1.2 strength=1.04 friction=1.02 lean=-1.6 stiffness=3.06}
here=$(mktemp -d /tmp/tonypi-rehearsal.XXXXXX) python=.venv/bin/python
export TONYPI_RUN_DIR=$here/run TONYPI_USER_DIR=$here/user TONYPI_ROBOT_LOCK=$here/robot.lock OMP_NUM_THREADS=1
mkdir -p "$TONYPI_RUN_DIR" "$TONYPI_USER_DIR/lab"
if [[ -n ${HIS:-} ]]; then
  cp "$HIS"/stance.json "$TONYPI_USER_DIR/" 2>/dev/null || echo "no stance.json in $HIS"
  cp "$HIS"/lab/*.json "$TONYPI_USER_DIR/lab/" 2>/dev/null || true
fi
trap 'kill $(jobs -p) 2>/dev/null; wait' EXIT

up() { # NAME, what Python has to be able to do: wait until it can
  for _ in {1..60}; do
    if "$python" -c "$2" 2>/dev/null; then return; fi
    sleep 1
  done
  echo "$1 did not start:"
  tail -n 20 "$here/$1.log"
  exit 1
}

# shellcheck disable=SC2086 # several NAME=NUMBER
"$python" -m tonypi.tonyd.server --sim --world $world >"$here/tonyd.log" 2>&1 &
up tonyd "from tonypi.tonyd.client import TonydClient as T; T().call('tether', on=False)"
"$python" -m tonypi.lab.cli serve --port "${PORT:-8790}" >"$here/lab.log" 2>&1 &
up lab "from tonypi.core.client import LabClient; LabClient().moves()"
if [[ -n ${SHOVE:-} ]]; then
  (sleep "$SHOVE" && "$python" -c "
import time
from tonypi.core import bus
bus.publish('sim.push', {'n': 9, 'deg': 0})
time.sleep(0.5)") &
fi

bad=0
for tool in "$@"; do
  echo "=== $tool"
  # shellcheck disable=SC2086 # the tool and its arguments
  "$python" tools/$tool || bad=1
done
echo "Everything about it is in $here"
exit "$bad"
