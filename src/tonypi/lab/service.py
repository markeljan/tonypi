"""The Lab: one object that owns calibration, the MuJoCo world, the live picture, the move library, what Tony believes
about the world he is in, and the link to the robot. The dashboard, the Claude agent, the MCP tools and the CLI all
call these methods, so every path to the body goes through the same simulate, judge, run."""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from tonypi.core import bus
from tonypi.core.client import BodyClient
from tonypi.core.feed import BodyFeed
from tonypi.core.paths import user_dir
from tonypi.mind.pictures import keep
from tonypi.motion.gait import MOVES as WALKS
from tonypi.tonyd.studio import parse_frames

from . import calibration as calib
from . import gate
from .again import recordings, watch
from .calibration import LAB_DIR, Calibration
from .check import STEPS, walked
from .joints import JOINTS, resolve, table
from .library import BASIC, Library
from .moves import MoveError, compile_move, full_pose, mirror_move, read_file, standing, validate
from .physics import LYING
from .practice import Practice
from .robot import NoRobot, RobotError
from .sim import LiveSim, radians, torso_up
from .worlds import TYPICAL, Belief

log = logging.getLogger(__name__)

OTHER_WORLDS, HOLDS_UP = 12, 0.75  # a move has to pass in this share of a dozen likely worlds too
IN_THE_STAND = "pose stand"  # where a simulation began
AT_ONCE_S = 0.05  # he answers so soon when he need not get ready first
OTHERWISE_DEG = 6  # a joint further than that from the stand: the preflight calls it moved (gate.POSE_DRIFT_COUNTS)
LONGEST_S = 120  # of somebody's frames
MEASURED = ("max_tilt_deg", "end_tilt_deg", "min_support_margin_mm", "ground_contacts", "self_collisions",
            "torque_saturation_s", "saturated_joint", "peak_joint_speed_dps", "end_tracking_error_deg", "displacement_m",
            "yaw_deg", "sim_seconds")
TOLD = ("dreaming", "dreamed", "practising", "practised", "foreseen", "compared", "moving", "moved", "fell", "recovered",
        "stopped", "warn")


class LabError(ValueError):
    pass


class Lab:
    def __init__(self, world, robot=None, cal: Calibration | None = None, root=LAB_DIR, live: bool = True) -> None:
        self.world = world
        self.robot = robot or NoRobot()
        self._cal = cal or Calibration.load(root / "calibration.json")
        self.library = Library(root)
        self.belief = Belief(root / "worlds.json", centre=world.physics.centre_mm)
        self.feed = BodyFeed() if self.robot.available else None
        self.live = LiveSim(world, self.body) if live else None
        self.listeners: list = []
        self.range_recorder = None
        self.fit_samples: list[dict] = []
        self._body_lock, self._practice_lock = threading.Lock(), threading.Lock()
        self.practice: Practice | None = None
        self.show_dreams = True
        self._ear = bus.subscribe("dream.scene", *TOLD, on_event=self._heard) if live else None

    @property
    def cal(self) -> Calibration:
        """The joints' zeros as they are in the file now: tools/find_middle.py writes there too."""
        self._cal.refresh()
        return self._cal

    # ---- events -----------------------------------------------------------------------------------------------------

    def emit(self, kind: str, /, **data) -> None:  # a warning has a `kind` of its own in `data`
        event = {"event": kind, "t": time.strftime("%H:%M:%S"), **data}
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:
                pass

    def _heard(self, ev) -> None:
        """What happens in the other processes, for the dashboard."""
        if ev.topic != "dream.scene":
            return self.emit(ev.topic, **{k: v for k, v in ev.data.items() if k != "frames"})
        if self.show_dreams and self.live.free():
            compiled = compile_move(ev.data["move"], self.cal, standing())
            if not compiled["errors"]:
                self.live.dream(self.world.evaluate(compiled)["trajectory"], ev.data["says"])

    # ---- reading ----------------------------------------------------------------------------------------------------

    def joints(self) -> list[dict]:
        rows, cal = table(), self.cal
        for r in rows:
            r["limits_deg"] = cal.limits_deg(r["id"])
        return rows

    def body_pose(self) -> dict[int, float] | None:
        if not self.robot.available:
            return None
        raw = self.robot.joints_raw()
        if any(raw.get(s) is None for s in JOINTS):
            return None
        cal = self.cal
        return {s: cal.to_deg(s, raw[s]) for s in JOINTS}

    def body(self) -> dict | None:
        """The real robot right now: pose (degrees per servo), held (the same, but what joints under power are told to
        hold), up (torso frame, None = standing), place (as in `BodyState`), head."""
        try:
            pose, held = self.body_pose(), self.robot.joints_held() if self.robot.available else None
        except (RobotError, RuntimeError, OSError):
            return None
        if pose is None or None in held.values():
            return None
        cal, s = self.cal, self.feed.latest(max_age=1.0)
        held = {i: cal.to_deg(i, held[i]) for i in JOINTS}
        if s is None:
            return {"pose": pose, "held": held, "up": None, "place": (0.0, 0.0, 0.0), "head": None}
        return {"pose": pose, "held": held, "up": torso_up(s.up) if s.tilt > gate.UPRIGHT_DEG else None, "place": s.place,
                "head": None if any(x != x for x in s.head) else s.head}

    def soles_off_mm(self) -> float | None:
        """How far his soles are from lying flat, both in one plane; None when he does not stand still. On a flat floor
        that says whether the joint zeros are right (Tony, 2026-12-22: 1.7 with the nominal ones, 10 with a bad set)."""
        now = self.feed.latest(max_age=1.0) if self.feed else None
        if now is None or now.tilt > gate.UPRIGHT_DEG or max(map(abs, now.gyro)) > 10:
            return None
        pose = self.body_pose()
        return None if pose is None else round(1000 * self.world.physics.soles_off(radians(pose)), 1)

    def status(self) -> dict:
        out = {"robot": self.robot.available and self.robot.ping(), "calibration": self.cal.summary()}
        if out["robot"]:
            try:
                out["state"] = self.robot.state()
                pose = self.body_pose()
                out["joints_deg"] = None if pose is None else {JOINTS[s].name: round(v, 1) for s, v in pose.items()}
                out["soles_off_mm"] = self.soles_off_mm()
            except Exception as e:
                out["robot_error"] = str(e)
        if self.live:
            out["sim"] = {"status": self.live.status, "joints_deg": {JOINTS[s].name: v for s, v in self.live.joints_deg().items()}}
        return out

    # ---- simulate ---------------------------------------------------------------------------------------------------

    def start_pose(self, start, move: dict | None = None) -> tuple[dict[int, float], tuple | None, str]:
        """(joint degrees, up direction or None when standing, where it came from). start: "auto" (the real body, or
        stand without one), "current", stand, home (every joint at zero) or another saved pose, face_down, on_back,
        on_side, or all 16 joints."""
        if isinstance(start, dict):
            pose = {resolve(k).sid: float(v) for k, v in start.items()}
            if set(pose) != set(JOINTS):
                raise LabError("an explicit start pose needs all 16 joints")
            return pose, None, "given"
        if start in (None, "auto", "current"):
            there = self.robot.available and self.robot.ping()
            real = self.body() if there and not (start != "current" and self._in_stance()) else None
            if real is not None:
                return real["held"], real["up"], "measured body pose"
            if start == "current":
                raise LabError("no measured body pose (robot not connected or a servo did not answer)")
            start = "stand"
        if start in ("stand", "home") and move and move["limits"].get("objective") == "recover":
            if after := move.get("after"):  # from his knees or his seat
                return full_pose(self.library.get(after)["move"], -1), None, f"the end of {after}"
            start = "on_back" if "back" in move["name"] else "face_down"
        poses = self.library.poses()
        if start not in poses and start not in LYING:
            raise LabError(f"unknown start pose {start!r}; known: {sorted([*poses, *LYING])}")
        pose = poses[start if start in poses else "home"]
        return {int(k): float(v) for k, v in pose.items()}, LYING.get(start), f"pose {start}"

    def resolve_move(self, move=None, name: str | None = None) -> dict:
        if (move is None) == (name is None):
            raise LabError("give a move (JSON) or the name of a saved move")
        return validate(move if move is not None else self.library.get(name)["move"])

    def simulate(self, move=None, name: str | None = None, start="auto", show: bool = True,
                 render: bool = False) -> dict:
        m = self.resolve_move(move, name)
        pose, up, source = self.start_pose(start, m)
        compiled = compile_move(m, self.cal, pose)
        report = {"id": uuid.uuid4().hex[:12], "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "start_source": source,
                  "compiled": compiled, "digest": compiled["digest"]}
        if compiled["errors"]:
            physics = None
            rows = [{"check": "compiles", "ok": False, "value": len(compiled["errors"]), "limit": 0, "severity": "block",
                     "why": "; ".join(compiled["errors"][:4])}]
        else:
            physics = self.world.evaluate(compiled, up, render=render)
            rows = gate.checks(compiled, physics)
            if gate.verdict(rows)["passed"]:
                rows.append(self._elsewhere(compiled, up))
        report.update(physics=physics or _empty_physics(), checks=rows, verdict=gate.verdict(rows))
        if (start in (None, "auto") and source != IN_THE_STAND and not report["verdict"]["passed"]
                and self._stands_otherwise()):
            return self.simulate(move, name, "stand", show, render)  # as he would do it: he gets ready first
        images = list((physics or {}).get("images") or [])
        self.library.save_report(report)
        self.library.note_sim(m["name"], report)
        if show and self.live and physics:
            self.live.play_trajectory(physics["trajectory"], f"sim {m['name']}: {report['verdict']['summary'][:60]}")
        self.emit("sim", move=m["name"], report=report["id"], passed=report["verdict"]["passed"],
                  summary=report["verdict"]["summary"])
        return self.brief(report) | ({"images_b64": images} if render else {})

    def walk(self, name: str, count: int = STEPS) -> dict:
        """A walk or a turn, steered by his balance step by step as on the robot, in a dozen worlds as likely as the real
        one. The dashboard shows the first of those that went the way most of them did."""
        trace, rows, verdicts = walked(self.world, name, self.cal, self.belief.worlds(OTHER_WORLDS, seed=1), count=count)
        n = sum(v["passed"] for v in verdicts)
        passed = n >= HOLDS_UP * OTHER_WORLDS
        k = next(i for i, v in enumerate(verdicts) if v["passed"] == passed)
        if self.live and rows[k]["finite"]:
            self.live.play_trajectory(self.world.trajectory(trace, k), f"sim {name}: works in {n} of {OTHER_WORLDS} worlds")
        self.emit("sim", move=name, passed=passed, summary=f"works in {n} of {OTHER_WORLDS} worlds")
        return {"move": name, "passed": passed, "verdict": verdicts[k]["summary"], "start": "stand",
                "metrics": {q: rows[k][q] for q in ("max_tilt_deg", "forward_m", "left_m", "yaw_deg")}}

    def trim(self) -> dict[int, int]:
        """Servo counts that tonyd takes out of everything it tells: calibration.json."""
        return self.robot.tonyd_calibration()["trim"] if self.robot.available else {}

    def in_degrees(self, frames: list, pose: dict[int, float]) -> list[dict]:
        """tonyd's frames ([ms, {servo: counts}], its calibration trim taken out) as poses of all joints, from `pose` on."""
        trim, out = self.trim(), []
        for ms, pos in frames:
            goals = {int(s): v + trim.get(int(s), 0) for s, v in pos.items() if int(s) in JOINTS}
            pose = pose | {s: self.cal.to_deg(s, raw) for s, raw in goals.items()}
            out.append({"ms": ms, "pose": pose})
        return out

    def simulate_frames(self, frames: list[dict], start="auto", friction: float = TYPICAL.friction, settle_s: float = 1.0,
                        render: bool = False) -> dict:
        """What tonyd's `play` would do with these frames ([{"ms", "pos": {servo: counts}}]). Nothing judges them: a bad
        one falls over, here, and nothing leads from here to the body."""
        parsed = parse_frames(frames)
        if sum(f.ms for f in parsed) > 1000 * LONGEST_S:
            raise LabError(f"longer than {LONGEST_S} s")
        pose, up, source = self.start_pose(start)
        compiled = {"start_deg": pose, "frames_deg": self.in_degrees([(f.ms, f.pos) for f in parsed], pose), "move": {}}
        p = self.world.evaluate(compiled, up, min(10.0, max(0.0, settle_s)), render, world=replace(TYPICAL, friction=friction))
        if self.live:
            self.live.play_trajectory(p["trajectory"], "sim: frames that nobody checked")
        tilt = p["max_tilt_deg" if up is None else "end_tilt_deg"]
        return {"start": source, "finite": p["finite"], "fell": tilt is None or tilt > gate.FALL_DEG,
                "contacts": p["ground_contacts"] + p["self_collisions"], "frame_b64": (p["images"] or [None])[-1]
                } | {k: p[k] for k in MEASURED}

    def _elsewhere(self, compiled: dict, up) -> dict:
        """The same move where the floor, the servos and the joints are a bit different, as they always are."""
        trace = self.world.run([compiled] * OTHER_WORLDS, self.belief.worlds(OTHER_WORLDS, seed=1), [up] * OTHER_WORLDS, seed=1)
        verdicts = [gate.verdict(gate.checks(compiled, r)) for r in self.world.judged(trace)]
        n, why = sum(v["passed"] for v in verdicts), [w for v in verdicts for w in v["blocked_by"]]
        return {"check": "holds up in other worlds", "ok": n >= HOLDS_UP * OTHER_WORLDS, "value": f"{n} of {OTHER_WORLDS}",
                "limit": f"{math.ceil(HOLDS_UP * OTHER_WORLDS)} of {OTHER_WORLDS}", "severity": "block",
                "why": "with another floor, weaker servos or joints a degree off it breaks: " + ", ".join(
                    f"{w} ({why.count(w)}x)" for w in sorted(set(why), key=why.count, reverse=True)[:3]) if why else ""}

    @staticmethod
    def brief(report: dict) -> dict:
        p = report["physics"]
        return {"report_id": report["id"], "move": report["compiled"]["move"]["name"],
                "passed": report["verdict"]["passed"], "verdict": report["verdict"]["summary"],
                "warnings": report["verdict"]["warnings"], "start": report["start_source"],
                "duration_s": report["compiled"]["duration_ms"] / 1000,
                "metrics": {k: p.get(k) for k in MEASURED},
                "failed_checks": [r for r in report["checks"] if not r["ok"]],
                "compile_errors": report["compiled"]["errors"]}

    def dream(self, about: str | None = None, seconds: float = 60, idea: dict | None = None) -> dict:
        """Ask the dreamer (a process of its own) to think about one kind of move, or about an idea, right now."""
        from .dream import EFFECTS

        if about is not None and about not in EFFECTS:
            raise LabError(f"he can dream about: {', '.join(EFFECTS)}")
        if idea is not None:
            validate(idea)
        answer = bus.subscribe("dreaming")
        try:
            bus.publish("dream.ask", {"about": about, "seconds": seconds, "idea": idea})
            if answer.get(2.0) is None:
                raise LabError("the dreamer is not running (tonypi-dream.service)")
        finally:
            answer.close()
        return {"asked": True, "about": about, "seconds": seconds, "then": "new moves appear in the library"}

    def dreams(self, since: float | None = None) -> dict:
        """What he does in his head, what came of it, what he can be asked to dream about, and how well his
        expectations of real moves have matched lately. since (epoch seconds): also how much he has tried since then and
        what is new, as far back as he has been switched on."""
        from .dream import EFFECTS

        last = bus.recent("dreaming", n=1)
        rows = [r for r in self.library.own() if r["author"] == "dream"]
        out = {"now": last[0].data | {"age_s": round(last[0].age())} if last and last[0].age() < 30 else None,
               "moves": [{"name": r["name"], "description": r["description"], "trials": r["trials"], "updated": r["updated"]}
                         for r in sorted(rows, key=lambda r: r["updated"], reverse=True)],
               "about": {name: e.says.format("N") for name, e in EFFECTS.items()},
               "expected": [ev.data | {"age_s": round(ev.age())} for ev in bus.recent("compared", n=12)]}
        if since is not None:
            age = time.time() - since
            thought, found = bus.recent("dreaming", n=100_000, max_age_s=age), bus.recent("dreamed", n=500, max_age_s=age)
            out["lately"] = {"tried": thought[-1].data["tried"] - thought[0].data["tried"] if thought else 0,
                             "new": [{k: ev.data[k] for k in ("name", "says", "holds_up")} for ev in found]}
        return out

    # ---- body -------------------------------------------------------------------------------------------------------

    def practise(self, minutes: float | None = None, keep_on: bool = False) -> dict:
        """He does on his body what he has only dreamed so far (practice.py), in the background. keep_on: and then what he
        dreams meanwhile, until somebody stops him. Returns what he will try now."""
        with self._practice_lock:
            waiting = self.practice if self.practice and self.practice.is_alive() else None
            if waiting and not waiting.waits.is_set():
                raise LabError("he is practising already")
            new = Practice(self, minutes, keep_on)
            if why := new.against():
                raise RobotError(why)
            if waiting:
                waiting.again(new)
            elif new.todo or keep_on:
                new.start()
                self.practice = new
        goes = waiting or new
        return {"moves": [name for name, _ in new.todo], "minutes": goes.minutes, "keeps_on": goes.keep_on}

    def _take_over(self) -> None:
        """Somebody asks for his body, so he stops practising."""
        if self.practice and self.practice is not threading.current_thread():
            self.practice.give_way()

    def run_report(self, report_id: str) -> dict:
        """Run a passed simulation on the body (re-checked right before submission). If it began in the stand, so does he."""
        self._take_over()
        report = self.library.report(report_id)
        if not self.robot.available:
            raise RobotError("no robot connected (simulator-only mode)")
        if not self._body_lock.acquire(blocking=False):
            raise RobotError("another lab move is running")
        try:
            name = report["compiled"]["move"]["name"]
            self.emit("body", move=name, phase="start", report=report_id)
            if report["start_source"] == IN_THE_STAND:
                self._gets_ready()
            trial = gate.run_on_body(self.robot, report["compiled"], report, self.cal)
        except Exception as e:
            self.emit("body", phase="refused", error=str(e), report=report_id)
            raise
        finally:
            self._body_lock.release()
        trial.update(move=name, report=report_id)
        self.library.note_trial(report["compiled"]["move"], trial)
        self.library.attach_trial(report_id, trial)
        self.emit("body", move=name, phase="done", ok=trial["ok"], sim_to_real=trial["sim_to_real"])
        return trial

    def try_move(self, move=None, name: str | None = None, execute: bool = False, render: bool = False) -> dict:
        """Simulate from the body's current pose; if it passes and execute is set, run it on the body at once."""
        if not execute:
            return {"simulation": self.simulate(move, name, render=render), "executed": False}
        return self._from_here(lambda report: {"body": self.run_report(report)}, move, name, render)

    def run_move(self, name: str, wait: bool = True) -> dict:
        """A saved move, if it holds up from where he is now. wait=False: it has begun when this returns, and tonyd's
        `moved` event says how it ended."""
        if wait:
            return self.try_move(name=name, execute=True)

        def later(run) -> None:
            def quietly() -> None:
                try:
                    run()
                except (RuntimeError, OSError, ValueError) as e:
                    log.warning("%s did not run: %s", name, e)
                    bus.publish("warn", {"text": f"I could not do {name}: {e}"})
            threading.Thread(target=quietly, name="lab-run", daemon=True).start()

        if self._is_down(self.resolve_move(name=name)):  # to get up takes seconds, so the answer is what will come then
            self._take_over()
            gate.able(self.robot)
            sim = self.simulate(name=name, start="stand")
            if sim["passed"]:
                later(lambda: self.try_move(name=name, execute=True))
            return self._answer(sim)

        def begin(report: str) -> dict:
            gate.preflight(self.robot, self.library.report(report)["compiled"])
            later(lambda: self.run_report(report))
            return {}

        return self._from_here(begin, name=name)

    def _is_down(self, move: dict) -> bool:
        """On the floor or on his knees, for a move that he does on his feet."""
        return (self.robot.available and not move["limits"]["allow_ground_contact"]
                and self.robot.state(fresh=True)["posture"] in ("lying", "kneeling", "sitting"))

    @staticmethod
    def _answer(sim: dict, **more) -> dict:
        return {"simulation": sim, "executed": sim["passed"], **more,
                **({} if sim["passed"] else {"reason": "simulation failed; the body did not move"})}

    def _in_stance(self) -> bool:
        """He stands in a pose of his own (tonyd/stance.py). Moves are made for bent knees, so he gets ready first."""
        return self.robot.available and self.robot.state(fresh=True).get("in_stance", False)

    def _stands_otherwise(self) -> bool:
        """On his feet, but not in the pose in which moves begin: somebody set him down like that, or his arms are up."""
        if not self.robot.available or self.robot.state(fresh=True)["posture"] != "standing" or not (body := self.body()):
            return False
        return max(abs(body["held"][i] - deg) for i, deg in standing().items()) > OTHERWISE_DEG

    def _gets_ready(self) -> bool:
        """He takes up the stand in which moves begin. False when there was nothing to do, or he may not move."""
        try:
            return self._stands_otherwise() and self.robot.act("ready", label="lab")["state"] == "done"
        except (RuntimeError, OSError):
            return False

    def _from_here(self, run, move=None, name: str | None = None, render: bool = False) -> dict:
        """Simulate from the pose he has now, and `run` the report if it passes. He gets up for it first, as for any other
        move, and waits as he is meanwhile, or gets ready when he stands in his stance. A second time when he is not where it
        began (his arms were sinking, or somebody moved him), and when it does not work from there because he stood otherwise
        than moves begin."""
        self._take_over()
        if self._is_down(self.resolve_move(move, name)):
            up = self.robot.act("get_up", label="lab")
            if up["state"] != "done":
                raise RobotError(f"Tony did not get up ({up.get('error') or up['state']})")
        for again in (True, False):
            with ThreadPoolExecutor(1) as helper:
                ready = helper.submit(self.robot.stay)
                try:
                    ready.result(AT_ONCE_S)
                    start = "current"
                except TimeoutError:  # he bends his knees, which takes a second: time to try it from the stand
                    start = "stand"
                sim = self.simulate(move, name, start=start, render=render)
                ready.result()
            if not sim["passed"]:
                if again and self._gets_ready():
                    continue
                return self._answer(sim)
            try:
                return self._answer(sim, **run(sim["report_id"]))
            except gate.Moved:
                if not again:
                    raise

    def can(self) -> list[dict]:
        """Every move he can be asked for by name: name, description, tags, how many steps to ask for (`count`), whether
        he made it up himself (`own`) and has done it (`done`), and what speaks against it now (`why`)."""
        rows = {r["name"]: {"name": r["name"], "description": r["description"], "tags": r["tags"], "count": 1,
                            "own": r["author"] != "basic", "done": r["trials"]["ok"] > 0, "why": None}
                for r in self.library.list()}
        rows |= {name: {"name": name, "description": read_file(BASIC / f"{name}.json")["description"], "tags": ["walk"],
                        "count": STEPS, "own": False, "done": False, "why": None} for name in WALKS}
        if self.robot.available:
            for m in self.robot.moves():
                if m["name"] in rows:
                    rows[m["name"]]["why"] = None if m["ok"] else m.get("why", "")
        return list(rows.values())

    def do(self, name: str, count: int = 1) -> dict:
        """What a person picked by name, on the body, and how it went (`job`). tonyd plays its own library, with every
        reflex; a move he made up goes through the simulator and the gate first."""
        if any(r["name"] == name for r in self.library.own()):
            got = self.run_move(name)
            return got["body"] if got["executed"] else {"job": None, "why": got["simulation"]["verdict"]}
        return {"job": self.robot.act(name, count)}

    def look_around(self) -> dict:
        """He turns left and right, and what he saw is one wide picture among his others (`photo`, its name there)."""
        if not self.robot.available:
            raise RobotError("no robot connected (simulator-only mode)")
        got = BodyClient().look_around()
        return {"photo": keep(got["jpeg"], "head", f"I looked around: {got['shows']}").name, "why": got["why"]}

    def go_back(self) -> dict:
        """He walks to where his cables were laid out. Answers like `BodyClient.go_back`."""
        if not self.robot.available:
            raise RobotError("no robot connected (simulator-only mode)")
        return BodyClient().go_back()

    def recordings(self) -> list[dict]:
        return recordings(user_dir() / "recordings")

    def watch_again(self, name: str) -> dict:
        """One of his last moves in the picture: the real Tony as he did it, and the simulated one as he had imagined it.
        "imagined" is False when that one only stands there."""
        path = user_dir() / "recordings" / Path(name).name
        if not path.is_file():
            raise LabError("he does not remember that one any more")
        seen = watch(self, path)
        self.live.play_trajectory(seen["imagined"] or self.live.still(), f"again: {name}", seen["real"])
        return {"text": seen["text"], "imagined": seen["imagined"] is not None}

    def pose_body(self, pose: dict, ms: int = 1000, hold_ms: int = 1500) -> dict:
        move = {"name": "lab_pose", "description": "direct pose from the dashboard",
                "keyframes": [{"ms": ms, "pose": pose, "hold_ms": hold_ms}]}
        return self.try_move(move, execute=True)

    def stop(self) -> dict:
        if self.robot.available:
            self.robot.stop(latch=True)
        if self.live:
            self.live.reset(self.live.joints_deg())
        self.emit("stop")
        return {"stopped": True, "latched": self.robot.available}

    # ---- library ----------------------------------------------------------------------------------------------------

    def save_move(self, move: dict, require_pass: bool = True, note: str = "") -> dict:
        m = validate(move)
        sim = None
        if require_pass:
            sim = self.simulate(m, start="stand", show=False)
            if not sim["passed"]:
                raise LabError(f"not saved: the move fails in simulation when he stands: {sim['verdict']}")
        out = self.library.save(m, note=note)
        if sim:
            self.library.note_sim(m["name"], self.library.report(sim["report_id"]))
        self.emit("library", saved=m["name"])
        bus.publish("skill_saved", {"name": m["name"], "description": m.get("description") or "", "source": "lab"})
        return out

    def mirror(self, name: str, new_name: str) -> dict:
        return self.save_move(mirror_move(self.library.get(name)["move"], new_name), note=f"mirror of {name}")

    # ---- calibration ------------------------------------------------------------------------------------------------

    def _saved(self, note: str, result: dict) -> dict:
        self.cal.save(note)
        self.emit("calibration", note=note)
        return result | {"calibration_digest": self.cal.digest()}

    def cal_capture_zero(self, ids=None, force: bool = False) -> dict:
        return self._saved("captured zero pose", calib.capture_zero(self.cal, self.robot, ids, force))

    def cal_nominal_zero(self) -> dict:
        return self._saved("back to the nominal zeros", calib.nominal_zero(self.cal))

    def cal_range_start(self, ids) -> dict:
        if self.range_recorder and self.range_recorder.running:
            raise LabError("a range recording is already running")
        self.range_recorder = calib.RangeRecorder(self.cal, self.robot, ids)
        self.range_recorder.start()
        return self.range_recorder.status()

    def cal_range_status(self) -> dict:
        return self.range_recorder.status() if self.range_recorder else {"running": False}

    def cal_range_finish(self, save: bool = True) -> dict:
        if not self.range_recorder:
            raise LabError("no range recording")
        result = self.range_recorder.finish(save)
        return self._saved("recorded joint ranges", {"ranges_deg": result}) if save else {"ranges_deg": result}

    def cal_sign_check(self, joint, deg: float = 15.0) -> dict:
        with gate.robot_lock():
            return calib.sign_check(self.cal, self.robot, self.live, joint, deg)

    def cal_confirm_sign(self, joint, same_direction: bool) -> dict:
        return self._saved(f"sign of {resolve(joint).name}", calib.confirm_sign(self.cal, joint, same_direction))

    def cal_speed(self, joint) -> dict:
        with gate.robot_lock():
            return self._saved(f"speed of {resolve(joint).name}", calib.measure_speed(self.cal, self.robot, joint))

    def cal_fit_sample(self) -> dict:
        st = self.robot.state()
        if st.get("tilt_deg") is None or st.get("lying"):
            raise LabError("Tony must be standing with a working IMU")
        sample = {"raw": {str(k): v for k, v in self.robot.joints_raw().items()}, "tilt_deg": st["tilt_deg"]}
        if any(v is None for v in sample["raw"].values()):
            raise LabError("a servo did not answer")
        self.fit_samples.append(sample)
        return {"samples": len(self.fit_samples), "tilt_deg": st["tilt_deg"]}

    def cal_fit(self, save: bool = False, ids=None) -> dict:
        fit = calib.fit_to_simulation(self.cal, self.world, self.fit_samples, ids)
        if save:
            for sid, zero in fit["zeros"].items():
                self.cal.set_joint(sid, zero=zero)
            self.cal.data["sim_fit"] = {k: v for k, v in fit.items() if k != "zeros"} | {"t": time.strftime("%Y-%m-%dT%H:%M:%S")}
            return self._saved("MuJoCo tilt fit", fit)
        return fit

    def cal_set(self, joint, **fields) -> dict:
        return self._saved(f"manual edit of {resolve(joint).name}", self.cal.set_joint(joint, **fields))

    def cal_push_limits(self) -> dict:
        """Copy the lab's calibrated ranges into tonyd's soft limits (a second fence below the lab)."""
        return {"tonyd": self.robot.set_soft_limits(self.cal.tonyd_limits())}


def _empty_physics() -> dict:
    return {"finite": False, "max_tilt_deg": 0, "end_tilt_deg": 0, "ground_contacts": [], "self_collisions": [],
            "trajectory": [], "end_joints_deg": {}}


__all__ = ["Lab", "LabError", "MoveError", "RobotError"]
