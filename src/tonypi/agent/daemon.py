"""tonypi-agent: the robot's always-on process.

Owns the speaker and mic; the body is tonyd's (every move goes through its socket). Commands come from the
terminal (Unix socket, see chat.py) or by voice ("hey Tony, <command>"). The newest command preempts the running
one; "stop" is handled without the LLM. Events (heard / say / action / info / done) are broadcast to every
connected terminal. {"op": "say", "text": ...} on the socket just speaks (used by the MCP server).
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import logging
import os
import queue
import socket
import threading
import time
from pathlib import Path

from tonypi.agent import vision
from tonypi.agent.body_link import BodyLink
from tonypi.agent.brain import STOP_RE, Brain, debug_command
from tonypi.agent.speech import Listener, Speaker
from tonypi.switch import LABEL, parse_switch, request_switch

log = logging.getLogger("tonypi.agent")
SOCK = os.environ.get("TONYPI_SOCK", "/run/tonypi/agent.sock")


ROBOT_LOCK = "/run/lock/tonypi-robot.lock"


def robot_reserved() -> bool:
    """Someone (a harness test, a script) holds the shared robot lock: this agent must not move or speak over it.
    The agent itself never holds the lock, so a held lock is always someone else's."""
    try:
        with open(ROBOT_LOCK, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        return False
    return False


class Agent:
    debug = False  # see __init__
    def __init__(self, voice: bool = True) -> None:
        self.speaker = Speaker()
        self.body = BodyLink(on_warn=self._on_warn)
        self.brain = Brain()
        self.jobs: queue.Queue = queue.Queue(maxsize=1)
        self.clients: set[socket.socket] = set()
        self.clients_lock = threading.Lock()
        self.ids = itertools.count(1)
        self.busy = threading.Event()
        self.notices: list[str] = []  # tonyd warnings that arrived mid-command
        self.debug = False  # "enable debug mode": play back what was heard and narrate every step
        self.listener = Listener(self.speaker, self._on_wake,
                                 lambda t, a=None, recording=None: self.submit(t, "voice", a, recording=recording)
                                 ) if voice else None

    # ---- events -----------------------------------------------------------------------------------------------

    def emit(self, type_: str, **kw) -> None:
        ev = {"type": type_, "t": round(time.time(), 2), **kw}
        log.info("%s %s", type_, {k: v for k, v in kw.items()})
        line = (json.dumps(ev) + "\n").encode()
        with self.clients_lock:
            for c in list(self.clients):
                try:
                    c.sendall(line)
                except OSError:
                    self.clients.discard(c)

    # ---- commands ---------------------------------------------------------------------------------------------

    def submit(self, text: str, source: str, audio: bytes | None = None, recording: bytes | None = None) -> int:
        """audio: the spoken command as WAV, planned from directly (TONYPI_VOICE=direct); text is then the rough
        transcript. recording: what the mic captured, played back in debug mode."""
        rid = next(self.ids)
        text = text.strip()
        self.emit("heard", id=rid, source=source, text=text)
        if not text:
            self.emit("info", id=rid, text="didn't catch a command after the wake phrase")
            if self.debug:
                self._announce("I heard the wake phrase, but no command.")
            self.emit("done", id=rid)
            return rid
        if (on := debug_command(text)) is not None:  # before STOP_RE: "stop debug mode" mustn't stop the robot
            self.debug = on
            self.emit("info", id=rid, text=f"debug mode {'on' if on else 'off'}")
            self._announce(f"Debug mode {'on' if on else 'off'}.")
            self.emit("done", id=rid)
            return rid
        # anything new interrupts what's running; "stop" does nothing else
        if (target := parse_switch(text)) is not None:  # "switch to live": hand Tony back to tonypi-voice
            if target == "local":  # this agent is the local brain
                self.emit("info", id=rid, text="already the local agent")
                self.speaker.say("I'm already the local agent.")
            else:
                self.emit("info", id=rid, text=f"switching to {target}")
                self.speaker.say(f"Switching to {LABEL[target]}.")
                request_switch(target)  # starting tonypi-voice stops this unit (they conflict)
            self.emit("done", id=rid)
            return rid
        if robot_reserved():  # another harness / test owns the robot: don't cancel or move anything of theirs
            self.emit("info", id=rid, text=f"ignored: the robot is reserved ({ROBOT_LOCK} is held)")
            self.emit("done", id=rid)
            return rid
        self.body.cancel()
        self.speaker.stop()
        if STOP_RE.match(text):
            self.emit("action", id=rid, name="stop", count=1)
            self.emit("done", id=rid)
            return rid
        try:
            self.jobs.get_nowait()  # drop a queued, not-yet-started command
        except queue.Empty:
            pass
        self.jobs.put((rid, text, audio, source == "voice", recording))
        return rid

    def _on_wake(self) -> None:
        self.emit("wake")

    def _announce(self, text: str) -> None:
        """Debug narration, spoken in the background (never while the mic is open for a command)."""
        self.emit("info", text=f"[debug] {text}")
        threading.Thread(target=self.speaker.say, args=(text,), daemon=True).start()

    def _worker(self) -> None:
        while True:
            rid, text, audio, voice, recording = self.jobs.get()
            self.busy.set()
            self.body.cancelled.clear()
            try:
                self._execute(rid, text, audio, voice, recording)
            except Exception as e:
                log.exception("command failed")
                self.emit("info", id=rid, text=f"error: {e}")
            finally:  # tonyd switches the servos off by itself once the body is idle
                self.busy.clear()
                self.emit("done", id=rid)
                while self.notices and not self.busy.is_set():
                    self.speaker.say(self.notices.pop(0))

    def _execute(self, rid: int, text: str, audio: bytes | None = None, voice: bool = False,
                 recording: bytes | None = None) -> None:
        """Moves start as soon as the streamed plan contains them (~0.9 s before it's complete), one after another in
        this thread (a new body.run preempts the running one); the reply is spoken as soon as it's known."""
        debug = self.debug

        def narrate(s: str) -> None:  # debug: spoken in order, blocking
            if not self.body.cancelled.is_set():
                self.emit("info", id=rid, text=f"[debug] {s}")
                self.speaker.say(s)

        if debug and voice and recording:
            self.speaker.play_wav(recording)  # what Tony heard; how he understood it shows in what he does next
        t = time.monotonic()
        self.emit("thinking", id=rid)
        todo: queue.Queue = queue.Queue()
        speech_threads: list[threading.Thread] = []
        speech_ready = threading.Event()

        def say(s: str) -> None:
            if s and not self.body.cancelled.is_set():
                self.emit("say", id=rid, text=s)
                self.speaker.say(s)

        class speech:  # joinable before the plan (and so its reply) exists
            @staticmethod
            def join() -> None:
                speech_ready.wait()
                speech_threads[0].join()

        def planner() -> None:
            reply = ""
            try:
                plan = self.brain.plan_stream(text, audio,  # debug: whole plan first, then step by step
                                              on_action=None if debug else lambda n, c: todo.put((n, c)))
                self.emit("plan", id=rid, actions=plan.actions, say=plan.say, source=plan.source,
                          seconds=round(time.monotonic() - t, 1))
                reply = plan.say
                for a in plan.actions[plan.early:]:
                    todo.put(a)
            finally:
                speech_threads.append(threading.Thread(target=say, args=(reply,), daemon=True))
                speech_threads[0].start()
                speech_ready.set()
                todo.put(None)

        threading.Thread(target=planner, name="planner", daemon=True).start()
        moved = stopped = False
        while (item := todo.get()) is not None:
            if stopped or self.body.cancelled.is_set():
                continue  # drain
            name, count = item
            label = name.replace("_", " ") + ("" if count == 1 else f" {count} times")
            if debug:
                speech.join()  # the reply first, then each step announced in order
                narrate(f"Starting {label}.")
            self.emit("action", id=rid, name=name, count=count)
            if name == "describe_view":
                self._describe(rid, say, speech)
            elif name == "report_status":
                speech.join()
                say(self._status_sentence())
            elif name != "stop":
                ok = self.body.run(name, count, lambda s: (speech.join(), say(s)))
                moved = moved or not name.startswith(("look_", "nod", "shake"))
                stopped = not ok
            if debug:
                narrate(f"{label.capitalize()} {'finished' if not stopped else 'stopped'}.")
        if moved:
            self.body.settle()
        speech.join()
        if voice and self.listener and not self.body.cancelled.is_set():
            self.listener.followup()  # spoken command answered: the next words need no "hey Tony"

    def _describe(self, rid: int, say, speech: threading.Thread) -> None:
        try:
            snap = Path(self.body.snapshot())
        except Exception as e:
            speech.join()
            say("My camera isn't working right now.")
            self.emit("info", id=rid, text=f"camera error: {e}")
            return
        self.emit("info", id=rid, text=f"snapshot saved to {snap}; describing (~25 s)")
        desc = vision.describe(snap, self.body.cancelled)
        speech.join()
        if desc:
            say(desc)

    def _status_sentence(self) -> str:
        st = self.body.status()
        parts = []
        if st["tilt_deg"] is not None:
            parts.append("I'm lying down." if st["lying"] else f"I'm upright, tilted {st['tilt_deg']:.0f} degrees.")
        if st["battery_mv"]:
            parts.append(f"My battery is at {st['battery_mv'] / 1000:.1f} volts.")
        if st["hottest"]:
            _, joint, temp = st["hottest"]
            parts.append(f"My warmest joint is my {joint}, at {temp} degrees.")
        return " ".join(parts) or "I can't read my sensors right now."

    # ---- background checks ------------------------------------------------------------------------------------

    def _on_warn(self, text: str) -> None:
        """tonyd's warnings (low battery, overheating, camera lost / back): said now, or once the command ends."""
        self.emit("info", text=text)
        if self.busy.is_set():
            self.notices.append(text)
        else:
            self.speaker.say(text)

    # ---- socket server ----------------------------------------------------------------------------------------

    def _serve(self) -> None:
        path = Path(SOCK)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(path))
        os.chmod(path, 0o660)
        srv.listen(8)
        log.info("listening on %s", path)
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        with self.clients_lock:
            self.clients.add(conn)
        try:
            for line in conn.makefile("r", encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    text = msg.get("text", "") if isinstance(msg, dict) else str(msg)
                except json.JSONDecodeError:
                    msg, text = None, line
                if isinstance(msg, dict) and msg.get("op") == "say":
                    self.emit("say", text=text)
                    threading.Thread(target=self.speaker.say, args=(text,), daemon=True).start()
                    conn.sendall((json.dumps({"type": "accepted", "op": "say"}) + "\n").encode())
                    continue
                if text == "/status":
                    st = self.body.status()
                    self.emit("status", **st, busy=self.busy.is_set())
                    continue
                rid = self.submit(text, "terminal")
                conn.sendall((json.dumps({"type": "accepted", "id": rid}) + "\n").encode())
        except OSError:
            pass
        finally:
            with self.clients_lock:
                self.clients.discard(conn)
            conn.close()

    def _return_to_live(self) -> None:
        """Local models "fallback": this offline agent only stands in while the cloud is unreachable. Once the
        internet has been back for a minute, hand Tony back to live mode (the units conflict: this one stops)."""
        from tonypi import local_models, switch

        net, ok_since = local_models.Connectivity(ttl_s=0), None
        while True:
            time.sleep(30)
            if local_models.mode() != "fallback":
                ok_since = None
                continue
            if not net.online():
                ok_since = None
            elif ok_since is None:
                ok_since = time.monotonic()
            elif time.monotonic() - ok_since >= 60:
                log.info("internet is back: switching to live mode (local models fallback)")
                self.speaker.say("I'm back online. Switching to my cloud brain.")
                switch.request_switch("live")
                return

    def run(self) -> None:
        threading.Thread(target=self._worker, name="worker", daemon=True).start()
        threading.Thread(target=self._return_to_live, name="return-to-live", daemon=True).start()
        threading.Thread(target=self._serve, name="socket", daemon=True).start()
        if self.listener:
            self.listener.start()
        ready = "Tony is ready." + (" Say hey Tony, then your command." if self.listener else "")
        try:
            if not self.body.status()["camera"]["ok"]:
                ready += " Camera disconnected."  # tonyd's own warning came before we were listening
        except Exception:
            log.exception("status at startup failed")
        self.speaker.say(ready)
        try:
            threading.Event().wait()
        finally:
            if self.listener:
                self.listener.stop()
            self.body.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-voice", action="store_true", help="terminal commands only (no mic)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Agent(voice=not args.no_voice).run()


if __name__ == "__main__":
    main()
