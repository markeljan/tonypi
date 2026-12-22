"""The Codex app-server on the owner's ChatGPT plan: the line to its threads, and GPT-Live, the voice that runs on one.

Two lifetimes: the process with its main thread (start_brain .. closed), and the realtime voice session on that thread
(start_gpt_live .. stop_gpt_live), which comes and goes. live.py builds the deep brain on top: what the thread is told,
its tools, and what becomes of its messages. docs/GPT_LIVE.md has what was learned about the voice.
"""

from __future__ import annotations

import asyncio
import fractions
import itertools
import json
import logging
import os
import time

import numpy as np

from tonypi.mind import models
from tonypi.voice.audio import MIC_CHUNK, MIC_RATE, NEVER, OUT_RATE, drain

log = logging.getLogger("tonypi.voice.codex")

VOICE = os.environ.get("TONYPI_VOICE_NAME", "cove")  # GPT-Live's
APPEND_MAX = 450  # characters in one message to GPT-Live


class Codex:
    def __init__(self, hub) -> None:
        self.hub, self.audio = hub, hub.audio
        self.proc = self.pc = self.dc = None
        self.tid: str | None = None  # the main thread
        self.closed = asyncio.Event()  # the app-server is gone
        self.voice_closed = asyncio.Event()  # the realtime session ended (or never started)
        self.voice_closed.set()
        self.voice_started_t = NEVER
        self.spoke_t = NEVER  # last time GPT-Live was handed something to say
        self.voice_gen = 0  # +1 per realtime session: ties delegations and bridged answers to their session
        self.default_model = False  # the plan does not know the GPT-Live we asked for: take the app-server's own
        self._sdp_q: asyncio.Queue = asyncio.Queue()
        self._starting = False  # a thread/realtime/start is in flight: closed/error events are an older session's
        self._stops_pending = 0  # thread/realtime/stop sent, its "closed (requested)" not seen yet
        self._codex_session_up = False  # Codex has a realtime session on the thread (even if our link died)
        self._mark_ready = lambda what: None
        self._pending: dict[int, asyncio.Future] = {}
        self._ids = itertools.count(1)

    @property
    def up(self) -> bool:
        return self.tid is not None and not self.closed.is_set()

    # ---- what live.py adds ----------------------------------------------------------------------------------------

    async def setup_thread(self) -> str:
        raise NotImplementedError

    async def on_server_request(self, method: str, params: dict) -> dict:
        raise NotImplementedError

    def on_notification(self, method: str, params: dict) -> None:
        raise NotImplementedError

    def on_dc_event(self, ev: dict) -> None:
        raise NotImplementedError

    def realtime_params(self, sdp: str) -> dict:
        raise NotImplementedError

    # ---- the app-server -------------------------------------------------------------------------------------------

    async def start_brain(self) -> None:
        """The app-server and its thread; they stay up while the voice session comes and goes."""
        if why := models.missing("codex"):
            raise RuntimeError(why)
        self.closed, self.tid, self._sdp_q, self._codex_session_up = asyncio.Event(), None, asyncio.Queue(), False
        env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")}  # the plan pays
        env["CODEX_HOME"] = str(models.codex_home())
        env["PATH"] = "/home/pi/.local/bin:/home/pi/tonypi/.venv/bin:" + env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        self.proc = await asyncio.create_subprocess_exec(
            models.binary("codex"), "app-server", "--listen", "stdio://", "--enable", "realtime_conversation",
            "-c", 'model_provider="openai"', stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=env, limit=1 << 24)
        asyncio.create_task(drain(self.proc.stderr, "codex"))
        asyncio.create_task(self._reader(self._sdp_q))
        await self._rpc("initialize", {"clientInfo": {"name": "tonypi-voice", "version": "2"},
                                       "capabilities": {"experimentalApi": True}})
        self.proc.stdin.write(b'{"method":"initialized","params":{}}\n')
        self.tid = await self.setup_thread()

    async def close(self) -> None:
        await self.stop_gpt_live()
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
        self.closed.set()

    async def _rpc(self, method: str, params: dict | None = None, timeout: float = 30) -> dict:
        if self.closed.is_set() or self.proc is None:
            raise ConnectionError("the codex app-server is not running")
        n = next(self._ids)
        fut = asyncio.get_running_loop().create_future()
        self._pending[n] = fut
        try:
            self.proc.stdin.write((json.dumps({"id": n, "method": method, "params": params or {}}) + "\n").encode())
            await self.proc.stdin.drain()
            msg = await asyncio.wait_for(fut, timeout)
        finally:  # timed out or cancelled: a late reply must find nothing (else the reader dies on it)
            self._pending.pop(n, None)
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg.get("result") or {}

    async def _reader(self, sdp_q: asyncio.Queue) -> None:
        closed = self.closed
        async for line in self.proc.stdout:
            if not line.strip():
                continue
            try:
                m = json.loads(line)
            except ValueError:
                continue
            try:
                await self._dispatch(m, sdp_q)
            except Exception:  # one bad message must not end the reader (the brain would go deaf for good)
                log.exception("app-server message %s", str(m)[:200])
        closed.set()
        self.voice_closed.set()
        for fut in self._pending.values():  # nothing will answer them: fail now, not after their timeouts
            if not fut.done():
                fut.set_exception(ConnectionError("the codex app-server has exited"))
        self._pending.clear()

    async def _dispatch(self, m: dict, sdp_q: asyncio.Queue) -> None:
        if "id" in m and "method" not in m:
            fut = self._pending.pop(m["id"], None)
            if fut is not None and not fut.done():
                fut.set_result(m)
            return
        meth, params = m.get("method", ""), m.get("params") or {}
        if "id" in m:  # a request from the app-server to us (a tool call, an approval, ...)
            asyncio.create_task(self._answer_server(m))
        elif meth == "thread/realtime/sdp":
            await sdp_q.put(params["sdp"])
        elif meth in ("thread/realtime/closed", "thread/realtime/error"):
            requested = meth == "thread/realtime/closed" and params.get("reason") == "requested"
            # an older session's: during a start, or the answer to a stop we sent (it may come late)
            stale = self._starting or (requested and self._stops_pending > 0)
            if requested and self._stops_pending > 0:
                self._stops_pending -= 1
            (log.info if requested else log.warning)("%s %s%s", meth, json.dumps(params)[:300],
                                                     " (an older session's: ignored)" if stale else "")
            if not stale:
                self._codex_session_up = False
                self.voice_closed.set()
        else:
            if (meth == "thread/realtime/item/started"
                    and (params.get("item") or {}).get("type") == "realtimeSessionStarted"):
                self._mark_ready("started")
            self.on_notification(meth, params)

    async def _answer_server(self, m: dict) -> None:
        try:
            out = {"id": m["id"], "result": await self.on_server_request(m["method"], m.get("params") or {})}
        except Exception as e:
            log.warning("server request %s failed: %s", m.get("method"), e)
            out = {"id": m["id"], "error": {"code": -32601, "message": str(e)}}
        self.proc.stdin.write((json.dumps(out) + "\n").encode())
        await self.proc.stdin.drain()

    # ---- GPT-Live -------------------------------------------------------------------------------------------------

    @property
    def gpt_live_on(self) -> bool:
        return self.dc is not None and self.dc.readyState == "open" and not self.voice_closed.is_set()

    async def start_gpt_live(self, model: str) -> None:
        """A realtime session on the thread (WebRTC); returns once it hears the microphone."""
        try:
            await self._start_gpt_live("" if self.default_model else model)
        except (ConnectionError, RuntimeError) as e:
            if self.default_model or not self.up:
                raise
            log.warning("%s did not start (%s): trying the app-server's own GPT-Live", model, e)
            await self._start_gpt_live("")
            self.default_model = True

    async def _start_gpt_live(self, model: str) -> None:
        from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
        import av

        if self._codex_session_up:  # an older session may still be up on Codex: end it first
            await self._stop_session()
        await self._close_pc()
        self.voice_closed = closed = asyncio.Event()
        ready = asyncio.Event()  # this session's: a late timer must not mark a newer session ready
        self.voice_gen += 1
        while not self._sdp_q.empty():
            self._sdp_q.get_nowait()
        audio = self.audio

        class Mic(MediaStreamTrack):
            kind = "audio"
            pts = 0

            async def recv(self):
                buf = await audio.next_chunk()
                f = av.AudioFrame(format="s16", layout="mono", samples=MIC_CHUNK)
                f.planes[0].update(buf)
                f.sample_rate, f.pts, f.time_base = MIC_RATE, self.pts, fractions.Fraction(1, MIC_RATE)
                self.pts += MIC_CHUNK
                return f

        self.pc = pc = RTCPeerConnection()
        pc.addTrack(Mic())
        self.dc = dc = pc.createDataChannel("oai-events")
        rs = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE)

        @pc.on("connectionstatechange")
        def on_state():  # a dead link Codex never reports (ICE consent lost) would leave him deaf and awake
            if pc.connectionState in ("failed", "closed"):
                (log.warning if pc.connectionState == "failed" else log.info)("WebRTC connection %s", pc.connectionState)
                closed.set()

        @pc.on("track")
        def on_track(track):
            async def pull():
                while True:
                    try:
                        frame = await track.recv()
                    except Exception:
                        return
                    for f in rs.resample(frame):
                        audio.speaker.stream(f.to_ndarray().reshape(-1).astype(np.int16))
            asyncio.create_task(pull())

        t0, seen = time.monotonic(), {}

        def mark_ready(what: str) -> None:
            # audio sent before the session started AND media flows (data channel open) is lost (the first commands
            # after a start were never heard): ready 1 s after both
            seen.setdefault(what, round(time.monotonic() - t0, 1))
            if len(seen) == 2:
                asyncio.get_running_loop().call_later(1.0, ready.set)
        self._mark_ready = mark_ready

        @dc.on("open")
        def on_open():
            mark_ready("open")
            asyncio.get_running_loop().call_later(8.0, ready.set)  # fallback if no "started" ever shows

        @dc.on("message")
        def on_msg(raw):
            try:
                ev = json.loads(raw)
                typ = ev.get("type", "")
                if typ == "output_audio_buffer.cleared":
                    audio.speaker.cut()
                elif typ == "error":
                    log.warning("live error: %s", json.dumps(ev)[:300])
                elif typ == "session.started":
                    mark_ready("started")
                elif typ == "session.closed":
                    closed.set()
                self.on_dc_event(ev)
            except Exception:
                log.exception("GPT-Live event %s", str(raw)[:200])

        async def unless_closed(aw, what: str):
            """aw, but fail at once if the session closes meanwhile (Codex reports an error)."""
            task, stop = asyncio.ensure_future(aw), asyncio.ensure_future(closed.wait())
            try:
                await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
                if not task.done():
                    raise ConnectionError(f"the realtime session closed while waiting for {what}")
                return task.result()
            finally:  # also when cancelled (a timeout): a leftover _sdp_q.get() would eat the next answer
                stop.cancel()
                if not task.done():
                    task.cancel()

        await pc.setLocalDescription(await pc.createOffer())
        params = {**self.realtime_params(pc.localDescription.sdp), **({"model": model} if model else {})}
        self._starting = True
        try:
            await self._rpc("thread/realtime/start", params)
            self._codex_session_up = True
        finally:
            self._starting = False
        answer = await unless_closed(self._sdp_q.get(), "the SDP answer")
        await pc.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        await unless_closed(ready.wait(), "the session to start")
        self.voice_started_t = time.monotonic()
        log.info("GPT-Live session up in %.1f s (%s; %s, voice %s)", time.monotonic() - t0, seen, model or "default",
                 VOICE)

    async def stop_gpt_live(self) -> None:
        """End the realtime session; the thread and the app-server stay."""
        await self._stop_session()
        await self._close_pc()

    async def _stop_session(self) -> None:
        # also when only our side saw the link die (voice_closed set locally): Codex may still hold the session
        if self.up and self._codex_session_up:
            self._codex_session_up = False
            self._stops_pending += 1
            try:
                await self._rpc("thread/realtime/stop", {"threadId": self.tid}, timeout=5)
            except Exception as e:
                log.warning("thread/realtime/stop: %s", e)
        self.voice_closed.set()

    async def _close_pc(self) -> None:
        pc, self.pc, self.dc = self.pc, None, None
        if pc:
            try:
                await pc.close()
            except Exception as e:
                log.warning("closing the WebRTC connection: %s", e)
            self.audio.speaker.cut()

    def _send(self, ev: dict) -> bool:
        # only into the current session: one going to sleep (hub.voice already "off") would drop it unheard
        if self.dc is None or self.dc.readyState != "open" or self.hub.voice != "on":
            return False
        self.dc.send(json.dumps(ev))
        if ev.get("channel") == "speakable":
            self.spoke_t = time.monotonic()  # GPT-Live starts talking ~1 s later: don't sleep in between
        return True

    def append(self, item_id: str, text: str, speak: bool = True) -> bool:
        """The answer to a delegation: spoken, or only for GPT-Live to know."""
        ok = True
        for i in range(0, len(text), APPEND_MAX):
            ok &= self._send({"type": "delegation.context.append", "delegation_item_id": item_id,
                              "channel": "speakable" if speak else "commentary",
                              "content": [{"type": "input_text", "text": text[i:i + APPEND_MAX]}]})
        return ok

    def gpt_live_say(self, text: str) -> bool:
        """Unprompted speech, without an open delegation."""
        return self._send({"type": "session.context.append", "channel": "speakable", "content": [{
            "type": "input_text", "text": "Say exactly these words to the user now, in your own voice, and add nothing: "
                                          f"{text[:APPEND_MAX - 90]}"}]})
