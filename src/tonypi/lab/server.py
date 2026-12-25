"""The lab's two web pages. /live is for looking in on Tony from a phone or a computer: what he imagines beside what he
does, his cameras, and every move to try. The dashboard at / is the workshop: chat with Claude (text, images, voice),
author/simulate/run/save moves, learn new ones and calibrate the servos.

    uv run --extra lab tonypi-lab serve                 # on the Pi, http://127.0.0.1:8770
    uv run --extra lab tonypi-lab serve --host 0.0.0.0  # LAN; requires the token printed at start

Every body action goes through Lab (simulate -> gate -> tonyd). The dashboard's "arm body" switch only lets runs through
the gate; it never skips it. The live page asks by name, as a brain does. STOP is always enabled.
"""

from __future__ import annotations

import asyncio
import io
import itertools
import json
import re
import secrets
import socket
import threading
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from tonypi.core import bus
from tonypi.core.feed import Eye
from tonypi.core.files import keep
from tonypi.home.album import app as album
from tonypi.motion.gait import MOVES as WALKS

from . import lab_sock
from .agent import MODELS
from .check import STEPS
from .joints import JOINTS
from .moves import standing
from .practice import MINUTES, plan

WEB = Path(__file__).parent / "web"
CONSOLE_OPS = {"ping", "state", "skills", "catalog", "job", "joints", "tether", "motions", "calibration",
               "servo_calibration"}  # read-only tonyd ops for the console; motion goes through the gate
DESK_S = 240  # the live page opens the desk camera for this long at a time: its maker allows only so much a day
NO_KEY = """<!doctype html><meta name=viewport content="width=device-width"><title>Tony</title>
<body style="font:18px/1.5 system-ui;max-width:32em;margin:15vh auto;padding:0 1.5em">
<h1 style="font-size:1.4em">This page needs Tony's key</h1>
<p>Open it with the link that carries the key. On a computer that already shows Tony, press &ldquo;On your phone&rdquo; and
scan the code.</p><p>On the robot, <code>tonypi-lab link</code> prints the link.</p>"""


class Hub:
    """Fan-out of lab events to every open dashboard."""

    def __init__(self) -> None:
        self.queues: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.log: list[dict] = []

    def publish(self, event: dict) -> None:
        self.log = (self.log + [event])[-200:]
        if self.loop is None:
            return
        for q in list(self.queues):
            self.loop.call_soon_threadsafe(_put, q, event)


def _put(q: asyncio.Queue, event: dict) -> None:
    if q.qsize() < 500:
        q.put_nowait(event)


def create_app(lab, agent, token: str | None = None) -> Starlette:
    hub = Hub()
    lab.listeners.append(hub.publish)
    meshes = {"payload": None}
    learn_state = {"refiner": None}

    async def body(request: Request) -> dict:
        try:
            return await request.json()
        except Exception:
            return {}

    def ok(value) -> JSONResponse:
        return JSONResponse(json.loads(json.dumps(value, default=str)))

    async def call(fn, *a, **k):
        try:
            return ok(await asyncio.to_thread(fn, *a, **k))
        except Exception as e:
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)

    # ---- pages ------------------------------------------------------------------------------------------------------

    async def index(request):
        return FileResponse(WEB / "index.html")

    async def live(request):
        return FileResponse(WEB / "live.html")

    async def api_phone(request):
        """This server's live page as a code to scan, with the key."""
        import segno

        url, out = f"{request.url.scheme}://{request.url.netloc}/live" + (f"?token={token}" if token else ""), io.BytesIO()
        segno.make(url, error="m").save(out, kind="svg", scale=6, border=2)
        return Response(out.getvalue(), media_type="image/svg+xml", headers={"cache-control": "no-store"})

    async def api_meshes(request):
        if meshes["payload"] is None:
            meshes["payload"] = await asyncio.to_thread(lab.world.mesh_payload)
        return ok(meshes["payload"])

    async def api_status(request):
        return await call(lambda: lab.status() | {"body_armed": agent.body_armed, "model": agent.model,
                                                  "effort": agent.effort, "events": hub.log[-30:]})

    async def api_joints(request):
        return await call(lab.joints)

    # ---- moves & simulation -------------------------------------------------------------------------------------------

    async def api_moves(request):
        if request.method == "POST":
            b = await body(request)
            return await call(lab.save_move, b["move"], note=b.get("note", "dashboard"))
        return await call(lambda: {"moves": lab.library.list(), "poses": lab.library.poses()})

    async def api_can(request):
        return await call(lambda: {"moves": lab.can()})

    async def api_do(request):
        b = await body(request)
        return await call(lab.do, str(b.get("move", "")), int(b.get("count", 1)))

    async def api_again(request):
        if request.method == "POST":
            b = await body(request)
            return await call(lab.watch_again, str(b.get("name", "")))
        return await call(lambda: {"moves": lab.recordings()})

    async def api_around(request):
        return await call(lab.look_around)

    async def api_back(request):
        return await call(lab.go_back)

    async def api_dreams(request):
        """What he dreams. POST {about, seconds}: dream about this now. POST {show}: his dreams in the picture or not."""
        if request.method == "POST":
            b = await body(request)
            if "show" in b:
                lab.show_dreams = b["show"] is True
                return ok({"show": lab.show_dreams})
            return await call(lab.dream, b.get("about"), b.get("seconds", 60))
        return await call(lambda: lab.dreams() | {"show": lab.show_dreams, "world": lab.belief.summary()})

    async def api_practise(request):
        """What he would practise. POST {minutes, keep_on}: do it."""
        if request.method == "POST":
            b = await body(request)
            return await call(lambda: lab.practise(b.get("minutes"), b.get("keep_on") is True))
        return await call(lambda: {"moves": [name for name, _ in plan(lab.library)], "minutes": MINUTES})

    async def api_move(request):
        name = request.path_params["name"]
        if request.method == "DELETE":
            return await call(lab.library.delete, name)
        return await call(lab.library.get, name)

    async def api_mirror(request):
        b = await body(request)
        return await call(lab.mirror, request.path_params["name"], b["new_name"])

    async def api_simulate(request):
        b = await body(request)
        if b.get("name") in WALKS:
            return await call(lab.walk, b["name"], max(1, min(5, int(b.get("count", STEPS)))))
        return await call(lab.simulate, b.get("move"), b.get("name"), start=b.get("start", "auto"),
                          render=bool(b.get("render")))

    async def api_run(request):
        b = await body(request)
        if not agent.body_armed:
            return JSONResponse({"error": "arm the body first (switch in the header)"}, status_code=400)
        return await call(lab.run_report, b["report_id"])

    async def api_try(request):
        b = await body(request)
        execute = bool(b.get("execute"))
        if execute and not agent.body_armed:
            return JSONResponse({"error": "arm the body first (switch in the header)"}, status_code=400)
        return await call(lab.try_move, b.get("move"), b.get("name"), execute=execute)

    async def api_reports(request):
        return await call(lambda: {"reports": lab.library.recent_reports()})

    async def api_report(request):
        rid = request.path_params["rid"]
        return await call(lab.library.report, rid)

    async def api_replay(request):
        rid = request.path_params["rid"]

        def replay():
            r = lab.library.report(rid)
            lab.live.play_trajectory(r["physics"]["trajectory"], f"replay {r['compiled']['move']['name']}")
            return {"replaying": rid}
        return await call(replay)

    async def api_report_image(request):
        rid, n = request.path_params["rid"], int(request.path_params["n"])
        if not rid.isalnum():
            return Response(status_code=404)
        p = lab.library.reports_dir / f"{rid}-{n}.jpg"
        return FileResponse(p) if p.exists() else Response(status_code=404)

    async def api_sim_pose(request):
        b = await body(request)
        from .joints import resolve

        return await call(lambda: lab.live.show_pose({resolve(k).sid: float(v) for k, v in b["pose"].items()},
                                                     float(b.get("seconds", 0.4))) or {"ok": True})

    async def api_sim_reset(request):
        b = await body(request)

        def reset():
            pose, up, source = lab.start_pose(b.get("start", "stand"))
            lab.live.reset(pose, up)
            return {"reset": source}
        return await call(reset)

    async def api_save_pose(request):
        b = await body(request)

        def save():
            source = b.get("source", "sim")
            pose = lab.body_pose() if source == "body" else lab.live.joints_deg()
            if pose is None:
                raise ValueError("no measured body pose")
            return lab.library.save_pose(b["name"], pose)
        return await call(save)

    # ---- body ---------------------------------------------------------------------------------------------------------

    async def api_arm(request):
        b = await body(request)
        agent.body_armed = bool(b.get("armed"))
        lab.emit("armed", armed=agent.body_armed)
        return ok({"body_armed": agent.body_armed})

    async def api_stop(request):
        return await call(lab.stop)

    async def api_unlatch(request):
        return await call(lambda: lab.robot.unlatch() or {"latched": False})

    async def api_body_pose(request):
        b = await body(request)
        if not agent.body_armed:
            return JSONResponse({"error": "arm the body first"}, status_code=400)
        return await call(lab.pose_body, b["pose"], int(b.get("ms", 1000)), int(b.get("hold_ms", 1500)))

    async def api_skill(request):
        b = await body(request)
        if not agent.body_armed:
            return JSONResponse({"error": "arm the body first"}, status_code=400)
        return await call(lab.robot.run_skill, b["skill"], int(b.get("count", 1)))

    async def api_skills(request):
        return await call(lab.robot.skills)

    async def api_relax(request):
        return await call(lambda: lab.robot.relax() or {"relaxed": True})

    async def api_say(request):
        b = await body(request)
        return await call(lambda: lab.robot.say(b["text"]) or {"said": b["text"]})

    async def api_head(request):
        b = await body(request)
        pan, tilt = float(b.get("pan", 0)), float(b.get("tilt", 0))

        return await call(lab.robot.head, pan, tilt)

    async def api_console(request):
        b = await body(request)
        op = str(b.get("op", ""))
        if op not in CONSOLE_OPS:
            return JSONResponse({"error": f"console ops: {sorted(CONSOLE_OPS)} (motion goes through the gate)"},
                                status_code=400)
        args = {k: v for k, v in (b.get("args") or {}).items() if k not in ("trim", "limits")}
        return await call(lambda: lab.robot.client.call(op, **args))

    async def eye(request):
        """One picture of a camera, the first newer than `after`: who asks again when it has arrived is never behind."""
        name, after = request.path_params["name"], int(request.query_params.get("after", 0))
        frame = await asyncio.to_thread(lambda: Eye(name).next(after, timeout=4) if name in ("head", "desk") else None)
        if frame is None or frame.age() > 10:
            return JSONResponse({"error": "no picture right now"}, status_code=404)
        jpeg = await asyncio.to_thread(frame.jpeg, 70, 640)
        return Response(jpeg, media_type="image/jpeg", headers={"x-seq": str(frame.seq), "cache-control": "no-store"})

    async def api_desk(request):
        bus.publish("home.watch", {"seconds": DESK_S, "why": "somebody looks in on Tony"}, src="lab")
        return ok({"seconds": DESK_S})

    # ---- chat & learning ----------------------------------------------------------------------------------------------

    async def api_chat(request):
        b = await body(request)
        images = [(i.get("media_type", "image/jpeg"), i["data"]) for i in b.get("images") or []]
        if agent.busy.locked():
            return JSONResponse({"error": "Claude is still working on the last message"}, status_code=409)
        lab.emit("chat", role="user", text=b.get("text", ""), images=len(images))

        def work():
            try:
                agent.chat(b.get("text", ""), images, on_event=hub.publish)
            except Exception as e:
                hub.publish({"event": "chat", "role": "error", "text": f"{type(e).__name__}: {e}"})
            hub.publish({"event": "chat_done"})
        threading.Thread(target=work, daemon=True).start()
        return ok({"accepted": True})

    async def api_chat_reset(request):
        agent.reset()
        return ok({"reset": True})

    async def api_settings(request):
        b = await body(request)
        if b.get("model") in MODELS:
            agent.model = b["model"]
        if b.get("effort") in ("low", "medium", "high", "xhigh", "max"):
            agent.effort = b["effort"]
        return ok({"model": agent.model, "effort": agent.effort})

    async def api_learn(request):
        b = await body(request)
        from .learn import Refiner

        if learn_state["refiner"] is not None:
            return JSONResponse({"error": "a learning run is in progress"}, status_code=409)
        try:
            move = b.get("move") or lab.library.get(b["name"])["move"]
            r = Refiner(lab, move, b.get("objective") or {"type": "stability"},
                        iterations=min(30, int(b.get("iterations", 10))), tune_timing=bool(b.get("tune_timing")),
                        start=b.get("start", "stand"), on_progress=lambda p: lab.emit("learn", **p))
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        learn_state["refiner"] = r

        def work():
            try:
                result = r.run()
                sim = lab.simulate(result["move"], start="stand")
                lab.emit("learn_done", result=result, simulation=sim)
            except Exception as e:
                lab.emit("learn_done", error=str(e))
            finally:
                learn_state["refiner"] = None
        threading.Thread(target=work, daemon=True).start()
        return ok({"started": True, "parameters": len(r.slots)})

    async def api_learn_cancel(request):
        if learn_state["refiner"]:
            learn_state["refiner"].cancelled.set()
        return ok({"cancelled": True})

    # ---- calibration --------------------------------------------------------------------------------------------------

    async def api_calibration(request):
        return await call(lab.cal.summary)

    async def api_cal_action(request):
        action = request.path_params["action"]
        b = await body(request)
        table = {
            "capture_zero": lambda: lab.cal_capture_zero(b.get("ids"), b.get("force") is True),
            "nominal_zero": lab.cal_nominal_zero,
            "range_start": lambda: lab.cal_range_start(b["ids"]),
            "range_status": lab.cal_range_status,
            "range_finish": lambda: lab.cal_range_finish(bool(b.get("save", True))),
            "sign_check": lambda: lab.cal_sign_check(b["joint"], float(b.get("deg", 15))),
            "confirm_sign": lambda: lab.cal_confirm_sign(b["joint"], bool(b["same_direction"])),
            "speed": lambda: lab.cal_speed(b["joint"]),
            "fit_sample": lab.cal_fit_sample,
            "fit": lambda: lab.cal_fit(bool(b.get("save")), b.get("ids")),
            "set": lambda: lab.cal_set(b["joint"], **b.get("fields", {})),
            "push_limits": lab.cal_push_limits,
            "torque_off": lambda: lab.robot.torque(b.get("ids") or range(1, 17), False) or {"torque": "off"},
        }
        if action not in table:
            return JSONResponse({"error": f"unknown calibration action {action}"}, status_code=404)
        if action in ("sign_check", "speed") and not agent.body_armed:
            return JSONResponse({"error": "arm the body first (this moves one joint)"}, status_code=400)
        return await call(table[action])

    # ---- live stream --------------------------------------------------------------------------------------------------

    async def ws(websocket: WebSocket):
        if token:
            given = websocket.query_params.get("token") or websocket.cookies.get("lab_token")
            if not given or not secrets.compare_digest(given, token):
                await websocket.close(code=4401)
                return
        await websocket.accept()
        q: asyncio.Queue = asyncio.Queue()
        hub.queues.add(q)
        hub.loop = asyncio.get_running_loop()

        async def sender():
            for tick in itertools.count():
                if lab.live:
                    await websocket.send_text(json.dumps({"event": "frame", **await asyncio.to_thread(lab.live.frame)}))
                while not q.empty():
                    await websocket.send_text(json.dumps(q.get_nowait(), default=str))
                if tick % 30 == 0 and lab.robot.available:
                    try:
                        state = {"state": await asyncio.to_thread(lab.robot.state)}
                    except Exception as e:
                        state = {"error": str(e)}
                    await websocket.send_text(json.dumps({"event": "robot", **state}, default=str))
                await asyncio.sleep(1 / 30)

        task = asyncio.create_task(sender())
        if lab.live:
            lab.live.viewers += 1
        try:
            while True:
                await websocket.receive_text()  # keepalive / ignored
        except WebSocketDisconnect:
            pass
        finally:
            task.cancel()
            hub.queues.discard(q)
            if lab.live:
                lab.live.viewers = max(0, lab.live.viewers - 1)

    class Auth(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if token and request.url.path not in ("/favicon.ico",):
                given = request.query_params.get("token") or request.cookies.get("lab_token") \
                    or request.headers.get("x-lab-token")
                if not given or not secrets.compare_digest(given, token):
                    return HTMLResponse(NO_KEY, status_code=401)
                response = await call_next(request)
                if request.query_params.get("token"):
                    response.set_cookie("lab_token", token, httponly=True, samesite="strict")
                return response
            return await call_next(request)

    routes = [
        Route("/", index), Route("/live", live), Route("/api/phone.svg", api_phone), Route("/api/can", api_can),
        Route("/api/do", api_do, methods=["POST"]), Route("/api/around", api_around, methods=["POST"]),
        Route("/api/back", api_back, methods=["POST"]),
        Route("/api/again", api_again, methods=["GET", "POST"]),
        Route("/api/meshes", api_meshes), Route("/api/status", api_status),
        Route("/api/joints", api_joints), Route("/api/moves", api_moves, methods=["GET", "POST"]),
        Route("/api/dreams", api_dreams, methods=["GET", "POST"]),
        Route("/api/practise", api_practise, methods=["GET", "POST"]),
        Route("/api/moves/{name}", api_move, methods=["GET", "DELETE"]),
        Route("/api/moves/{name}/mirror", api_mirror, methods=["POST"]),
        Route("/api/simulate", api_simulate, methods=["POST"]), Route("/api/run", api_run, methods=["POST"]),
        Route("/api/try", api_try, methods=["POST"]), Route("/api/reports", api_reports),
        Route("/api/reports/{rid}", api_report), Route("/api/reports/{rid}/replay", api_replay, methods=["POST"]),
        Route("/api/reports/{rid}/image/{n:int}", api_report_image),
        Route("/api/sim/pose", api_sim_pose, methods=["POST"]), Route("/api/sim/reset", api_sim_reset, methods=["POST"]),
        Route("/api/poses", api_save_pose, methods=["POST"]),
        Route("/api/arm", api_arm, methods=["POST"]), Route("/api/stop", api_stop, methods=["POST"]),
        Route("/api/unlatch", api_unlatch, methods=["POST"]), Route("/api/body/pose", api_body_pose, methods=["POST"]),
        Route("/api/skill", api_skill, methods=["POST"]), Route("/api/skills", api_skills),
        Route("/api/relax", api_relax, methods=["POST"]), Route("/api/say", api_say, methods=["POST"]),
        Route("/api/head", api_head, methods=["POST"]), Route("/api/console", api_console, methods=["POST"]),
        Route("/eye/{name}.jpg", eye), Route("/api/desk", api_desk, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]), Route("/api/chat/reset", api_chat_reset, methods=["POST"]),
        Route("/api/settings", api_settings, methods=["POST"]),
        Route("/api/learn", api_learn, methods=["POST"]), Route("/api/learn/cancel", api_learn_cancel, methods=["POST"]),
        Route("/api/calibration", api_calibration),
        Route("/api/calibration/{action}", api_cal_action, methods=["POST"]),
        WebSocketRoute("/ws", ws), Mount("/desk", album()), Mount("/static", StaticFiles(directory=WEB), name="static"),
    ]
    return Starlette(routes=routes, middleware=[Middleware(Auth)] if token else [])


def lab_token(root: Path) -> str:
    p = root / "token"
    if not (p.exists() and re.fullmatch(r"[\w-]{16,}", p.read_text().strip())):  # with an empty one it would let everybody in
        keep(p, secrets.token_urlsafe(18), mode=0o600)
    return p.read_text().strip()


# ---- for Tony's brains ------------------------------------------------------------------------------------------------

def brain_app(lab) -> Starlette:
    """The lab without a page: POST /<op> with a JSON object, for core.client.LabClient on `lab_sock()`. Whoever may
    open that socket may move the body, as with tonyd's: the gate and the preflight decide, not an armed switch."""

    def moves(b):
        rows = [{k: r[k] for k in ("name", "description", "tags", "trials", "author", "duration_ms")}
                | {"ok": (r["last_sim"] or {"passed": True})["passed"]} for r in lab.library.own()]
        return {"moves": rows, "joints": lab.joints(), "stand": {JOINTS[s].name: deg for s, deg in standing().items()},
                "calibration_complete": lab.cal.summary()["complete"]}

    ops = {
        "moves": moves, "dreams": lambda b: lab.dreams(b.get("since")),
        "world": lambda b: lab.belief.summary() | {"soles_off_mm": lab.soles_off_mm()},
        "try": lambda b: lab.try_move(b.get("move"), b.get("name"), execute=b.get("run") is True),
        "frames": lambda b: lab.simulate_frames(**b),
        "run": lambda b: lab.run_move(b["name"], b.get("wait") is not False),
        "save": lambda b: lab.save_move(b["move"], note=str(b.get("note", ""))),
        "dream": lambda b: lab.dream(b.get("about"), b.get("seconds", 60), b.get("idea")),
        "practise": lambda b: lab.practise(b.get("minutes"), b.get("keep_on") is True),
    }

    async def do(request: Request) -> JSONResponse:
        op = ops.get(request.path_params["op"])
        if op is None:
            return JSONResponse({"error": f"the lab knows {', '.join(ops)}"}, status_code=404)
        try:
            return JSONResponse(json.loads(json.dumps(await asyncio.to_thread(op, await request.json()), default=str)))
        except KeyError as e:
            return JSONResponse({"error": f"{e} is missing"}, status_code=400)
        except Exception as e:
            return JSONResponse({"error": str(e) or type(e).__name__}, status_code=400)

    return Starlette(routes=[Route("/{op}", do, methods=["POST"])])


def open_door(lab):
    """Serve the brains on a Unix socket, in a thread of its own. Returns the server (`should_exit` ends it)."""
    import uvicorn

    path = lab_sock()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    door.bind(str(path))
    path.chmod(0o660)
    door.listen(16)  # who calls while the rest starts waits a moment
    brains = uvicorn.Server(uvicorn.Config(brain_app(lab), log_level="warning", lifespan="off"))
    threading.Thread(target=brains.run, kwargs={"sockets": [door]}, name="lab-brains", daemon=True).start()
    return brains


def serve(lab, agent, host: str, port: int, token: str | None) -> None:
    """The dashboard on the network and the brains' door, until the process is told to stop."""
    import uvicorn

    brains = open_door(lab)
    uvicorn.run(create_app(lab, agent, token), host=host, port=port, log_level="warning")
    brains.should_exit = True
