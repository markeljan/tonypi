"""Can Claude use Tony's own tools when it thinks for him? His tool server runs here, with a memory of its own and no body.
A few made-up questions on the owner's Claude plan.

    uv run python wip/own_tools.py [ROUTE]"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

RUN = tempfile.mkdtemp(prefix="tony-", dir="/tmp")
os.environ.update({"TONYPI_RUN_DIR": RUN, "TONYPI_BRAIN_DIR": RUN + "/brain"})
os.environ.pop("TONYPI_MCP_PROFILE", None)
from tonypi.mind import models, soul  # noqa: E402
from tonypi.mind.memory import memory  # noqa: E402

memory().note("Sam's car makes a grinding noise when braking.", "fact", "human", source="owner")
with socket.socket() as s:
    if s.connect_ex(("127.0.0.1", 8765)) == 0:
        sys.exit("something else answers on port 8765, so nothing was tried")
log = open(RUN + "/server.log", "w")
server = subprocess.Popen([sys.executable, "-m", "tonypi.mcp_server"], stdout=log, stderr=subprocess.STDOUT)
run, calls = subprocess.run, []


def noted(cmd, **kw):
    p = run(cmd, **kw)
    for line in (p.stdout or "").splitlines():
        d = json.loads(line) if line.startswith("{") else {}
        if d.get("type") == "system" and d.get("subtype") == "init":
            calls.append(f"servers {[(s['name'], s['status']) for s in d.get('mcp_servers', [])]}, tools {len(d.get('tools', []))}")
        for b in (d.get("message") or {}).get("content") or [] if d.get("type") in ("assistant", "user") else []:
            if isinstance(b, dict) and b.get("type") == "tool_use":
                calls.append(f"{b['name']}({json.dumps(b['input'])[:120]})")
            if isinstance(b, dict) and b.get("type") == "tool_result":
                calls.append(f"= {str(b.get('content'))[:160]}")
    return p


models.subprocess.run = noted
try:
    time.sleep(5)
    print("the server runs:", server.poll() is None)
    r = models.Route(*(sys.argv[1] if len(sys.argv) > 1 else "claude:claude-opus-5-6:medium").split(":"))
    for q in ("What did I say about my car? You do not have it in mind, so look into your memory.",
              "Remember that my sister is called Alex.", "Do your trick with the hat: wave, then tell me how full your battery is.",
              "Write a file called hello.txt on your computer."):
        system = soul.prompt("think", "- My human's name is Sam.", f"It is {time.strftime('%A %d %B %Y, %H:%M')}.")
        t = time.monotonic()
        calls.clear()
        try:
            said = models.RUNNERS[r.via](r, q, system, None, [], 180, True)
        except Exception as e:
            said = f"!!! {type(e).__name__}: {str(e)[:300]}"
        print(f"\n{q}\n  {time.monotonic() - t:.1f} s  {said!r}", *calls, sep="\n     ", flush=True)
finally:
    server.terminate()
    server.wait(10)
    log.close()
    print("\nthe server's log ends with:\n" + open(RUN + "/server.log").read()[-600:])
