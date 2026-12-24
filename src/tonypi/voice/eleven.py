"""The Teddy voice: an ElevenLabs agent that hears, answers and speaks in one connection.

`Account` keeps the agent in the owner's workspace the way this file describes it (the voice, the model that thinks, the
tools, the settings) and says exact words in the same voice. `ElevenTalk` is one conversation with it. What he remembers and
how his body is goes along with each conversation; it is not stored in the agent. `read_along` is a second pair of ears for
the words while they are still being said, which the agent keeps to itself until the turn is over.

It needs ELEVENLABS_API_KEY. His voice is the one called Teddy in that workspace, or ELEVENLABS_VOICE_ID.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from urllib.parse import urlencode

import httpx2
from websockets.asyncio.client import connect

from tonypi.brain import live_dir
from tonypi.core.files import keep, kept
from tonypi.mind import soul
from tonypi.mind.models import Route
from tonypi.voice.audio import MIC_RATE, NEVER, Audio, Speaker
from tonypi.voice.hands import SIGNS, about_signs
from tonypi.voice.talk import TOOLS, Talk

log = logging.getLogger("tonypi.voice.eleven")

API = os.environ.get("ELEVENLABS_URL", "https://api.elevenlabs.io")
NAME = "Teddy (TonyPi)"  # the agent, in the owner's workspace
SPEECH = "eleven_v4_turbo"
EARS = "scribe_v3_live"
BACKUPS = ("gemini-helium", "deepseek-v41-flash-1214")  # one of them thinks when the voice's own model is silent for 2 s
OUT_RATE = 24_000
ADDRESS_S = 600  # the address of a conversation can be used for 15 minutes
HUSH_S = 3  # so long after he was interrupted the rest of what he wanted to say may still be coming in
QUIET_S = 7  # so long the agent waits at most for more after a single word
CANNOT = "I can't reach my mind right now."  # he carries the sound of it with him, for when nothing can be reached
SILENT = "Stay silent. Use it whenever nothing needs saying: the words were not meant for you (a television, people talking " \
         "to each other), or silence is the better answer."
UNSAID = re.compile(r"\W*skip(_|\s?turn\b|\W*$)", re.I)  # now and then he writes that tool's name and does not call it
EMOJI = re.compile("[\u2600-\u27bf\u2b00-\u2bff\u200d\ufe0f\U0001f000-\U0001faff]+\\s*")  # the voice leaves them out by itself
EVENTS = ["conversation_initiation_metadata", "ping", "audio", "interruption", "user_transcript", "agent_response",
          "agent_response_correction", "client_tool_call", "client_error"]


class Gone(RuntimeError):
    """What we remember of the workspace is not there any more."""


def cannot() -> bytes:
    """CANNOT in his voice, or nothing when it was never fetched."""
    try:
        return (live_dir() / "cannot.pcm").read_bytes()
    except OSError:
        return b""


def tool_configs() -> dict[str, dict]:
    """His tools in ElevenLabs' words. None makes anybody wait: what takes long answers when it has begun."""
    return {t.name: {"type": "client", "name": t.name, "description": t.description, "expects_response": True,
                     "response_timeout_secs": 30, "pre_tool_speech": "off", "tool_error_handling_mode": "passthrough",
                     **({"parameters": {"type": "object", "properties": {
                         k: {"description": k, **v} for k, v in t.properties.items()}, "required": list(t.required)}}
                        if t.properties else {})}
            for t in TOOLS.values()}


def agent_config(voice: str, route: Route, tool_ids: list[str]) -> dict:
    return {"name": NAME, "tags": ["tonypi"], "conversation_config": {
        "agent": {"first_message": "", "language": "en", "prompt": {
            "prompt": soul.prompt("voice"), "llm": route.model, "reasoning_effort": route.effort or None,
            "service_tier": route.tier or "standard",
            "backup_llm_config": {"preference": "override", "order": [m for m in BACKUPS if m != route.model][:1]},
            "cascade_timeout_seconds": 2,
            "temperature": None, "tool_ids": tool_ids, "ignore_default_personality": True, "built_in_tools": {
                "skip_turn": {"type": "system", "name": "skip_turn", "description": SILENT,
                              "params": {"system_tool_type": "skip_turn", "wait_timeout_secs": -1}}}}},
        # He never speaks up only because it is quiet. "eager" is no quicker and takes every third half-second pause for
        # the end; with "patient" a lone "Stop." can take 5 s (docs/MIND.md).
        "turn": {"turn_timeout": -1, "silence_end_call_timeout": -1, "turn_eagerness": "normal", "speculative_turn": True,
                 "spelling_patience": "off"},
        "asr": {"quality": "high", "provider": EARS, "user_input_audio_format": f"pcm_{MIC_RATE}",
                "keywords": ["Teddy", "Tony"]},
        "vad": {"background_voice_detection": False},  # people talk to him from across the room
        "tts": {"model_id": SPEECH, "voice_id": voice, "agent_output_audio_format": f"pcm_{OUT_RATE}",
                "expressive_mode": False},  # deadpan
        "conversation": {"max_duration_seconds": 7200, "client_events": EVENTS}},
        "platform_settings": {"auth": {"enable_auth": True}, "privacy": {"record_voice": False, "retention_days": 1},
                              "overrides": {"conversation_config_override": {"agent": {"prompt": {"prompt": True}}}}}}


class Account:
    def __init__(self, route: Route, http: httpx2.AsyncClient | None = None) -> None:
        self.route = route  # the model that thinks for the voice
        self.http = http or httpx2.AsyncClient(base_url=API, timeout=10, limits=httpx2.Limits(keepalive_expiry=120),
                                               headers={"xi-api-key": os.environ.get("ELEVENLABS_API_KEY", "")})
        self.file = live_dir() / "eleven.json"  # what was made: {"voice", "agent", "tools": ids, "want", "cannot"}
        self._busy = asyncio.Lock()
        self._refused = ""  # a "want" that ElevenLabs did not accept
        self._next: tuple[str, float] = ("", 0.0)  # an address kept ready, and until when it is good

    async def _call(self, method: str, path: str, **kw) -> dict:
        r = await self.http.request(method, path, **kw)
        if r.status_code == 404:
            raise Gone(f"{path}: {r.text[:200]}")
        if r.is_error:
            raise RuntimeError(f"ElevenLabs {method} {path}: {r.status_code} {r.text[:300]}")
        return r.json()

    # ---- the agent -----------------------------------------------------------------------------------------------

    async def voice(self) -> str:
        """The voice the owner made for him; a designed one before a clone."""
        if own := os.environ.get("ELEVENLABS_VOICE_ID") or self._made().get("voice"):
            return own
        rows = (await self._call("GET", "/v2/voices", params={"search": "Teddy", "page_size": 100}))["voices"]
        if not (rows := [v for v in rows if "teddy" in v["name"].lower()]):
            raise RuntimeError("there is no voice called Teddy in the ElevenLabs workspace")
        return min(rows, key=lambda v: v.get("category") != "generated")["voice_id"]

    def _made(self) -> dict:
        return kept(self.file, {})

    async def agent(self) -> str:
        """The id of his agent, made or brought up to date when it has to be. When ElevenLabs refuses a change, he goes on
        with the one he has: an old tool is better than no voice. The next start tries again."""
        async with self._busy:
            voice, made = await self.voice(), self._made()
            want = hashlib.sha256(json.dumps([tool_configs(), agent_config(voice, self.route, [])]).encode()).hexdigest()
            if want not in (made.get("want"), self._refused):
                tools = made.get("tools") or {}
                try:
                    agent, tools = await self._make(voice, made.get("agent", ""), tools)
                except Gone:  # somebody tidied up the workspace
                    agent, tools = await self._make(voice, "", {})
                except RuntimeError as e:
                    if not made.get("agent"):
                        raise
                    log.error("the agent %r stays as it was: %s", NAME, e)
                    self._refused, want, agent = want, made.get("want"), made["agent"]
                else:
                    log.info("the agent %r is up to date", NAME)
                made = {"agent": agent, "tools": tools, "voice": voice, "want": want}
                keep(self.file, made)
            return made["agent"]

    async def _make(self, voice: str, agent: str, tools: dict[str, str]) -> tuple[str, dict[str, str]]:
        if not agent:
            agent, tools = await self._find()
        for name, config in tool_configs().items():
            if name in tools:
                await self._call("PATCH", f"/v1/convai/tools/{tools[name]}", json={"tool_config": config})
            else:
                tools[name] = (await self._call("POST", "/v1/convai/tools", json={"tool_config": config}))["id"]
        body = agent_config(voice, self.route, [tools[name] for name in TOOLS])
        if agent:
            await self._call("PATCH", f"/v1/convai/agents/{agent}", json=body)
        else:
            agent = (await self._call("POST", "/v1/convai/agents/create", json=body))["agent_id"]
        return agent, tools

    async def _find(self) -> tuple[str, dict[str, str]]:
        """An agent and tools made from here before, by a robot that has forgotten it: the newest of that name. ElevenLabs'
        own search by name does not find it (2026-12-23)."""
        ask = {"page_size": 100, "archived": "false", "sort_by": "created_at", "sort_direction": "desc"}
        page = await self._call("GET", "/v1/convai/agents", params=ask)
        while not (agent := next((a["agent_id"] for a in page["agents"] if a["name"] == NAME), "")):
            if not page.get("has_more"):
                return "", {}
            page = await self._call("GET", "/v1/convai/agents", params={**ask, "cursor": page["next_cursor"]})
        prompt = (await self._call("GET", f"/v1/convai/agents/{agent}"))["conversation_config"]["agent"]["prompt"]
        tools = {}
        for tool_id in prompt.get("tool_ids") or []:
            name = (await self._call("GET", f"/v1/convai/tools/{tool_id}"))["tool_config"]["name"]
            if name in TOOLS:
                tools[name] = tool_id
        return agent, tools

    # ---- what it is for ------------------------------------------------------------------------------------------

    async def address(self) -> str:
        """Where the next conversation is held. The one kept ready saves half a second when somebody starts talking."""
        await self.agent()  # it may have to think with another model by now
        (url, until), self._next = self._next, ("", 0.0)
        return url if time.monotonic() < until else await self._sign()

    async def get_ready(self) -> None:
        """Called now and then: keep a fresh address, and the sentence for when there is none."""
        if time.monotonic() > self._next[1]:
            self._next = await self._sign(), time.monotonic() + ADDRESS_S
        if not (self._made().get("cannot") and cannot()):  # nor after a change of his voice, which writes the file anew
            (live_dir() / "cannot.pcm").write_bytes(b"".join([pcm async for pcm in self._speech(CANNOT)]))
            keep(self.file, {**self._made(), "cannot": True})

    async def _sign(self) -> str:
        ask = "/v1/convai/conversation/get-signed-url"
        try:
            return (await self._call("GET", ask, params={"agent_id": await self.agent()}))["signed_url"]
        except Gone:
            self.file.unlink(missing_ok=True)
            return (await self._call("GET", ask, params={"agent_id": await self.agent()}))["signed_url"]

    async def speak(self, text: str, speaker: Speaker) -> None:
        """Exactly these words, in his voice, with or without a conversation."""
        cuts = speaker.cuts
        async for pcm in self._speech(text):
            if speaker.cuts != cuts:  # somebody talked over him
                return
            speaker.say(pcm, OUT_RATE)

    async def _speech(self, text: str) -> AsyncIterator[bytes]:
        async with self.http.stream("POST", f"/v1/text-to-speech/{await self.voice()}/stream",
                                    params={"output_format": f"pcm_{OUT_RATE}"},
                                    json={"text": text, "model_id": SPEECH}) as r:
            if r.is_error:
                raise RuntimeError(f"ElevenLabs speech: {r.status_code} {(await r.aread())[:300]!r}")
            half = b""  # of a sample
            async for piece in r.aiter_bytes():
                piece = half + piece
                half = piece[len(piece) & ~1:]
                yield piece[:len(piece) & ~1]


class ElevenTalk(Talk):
    MORE = about_signs()

    def __init__(self, brain, route: Route, account: Account) -> None:
        super().__init__(brain, route)
        self.account = account
        self.ws = None
        self.rate = OUT_RATE
        self.last = -1  # the number of the newest answer that he has begun to say
        self.dead = -1  # what was made before this event was talked over
        self.unsaid = -1  # ... and this one is no answer: he wanted to stay silent
        self.begins = NEVER  # when the newest answer is to be heard
        self.hush_t = NEVER  # he was interrupted, and the agent does not know it yet ...
        self.fresh = math.inf  # ... but from this number on it answers what he has been told since then
        self.turn_t = NEVER  # when the agent last took somebody's words as finished

    async def _open(self, prompt: str) -> None:
        self.ws = await connect(await self.account.address(), open_timeout=5, ping_interval=10, ping_timeout=10,
                                max_size=None, compression=None)
        await self._send(type="conversation_initiation_client_data",
                         conversation_config_override={"agent": {"prompt": {"prompt": prompt}}})
        while (m := json.loads(await self.ws.recv())).get("type") != "conversation_initiation_metadata":
            await self._on(m)
        self.rate = int(m["conversation_initiation_metadata_event"]["agent_output_audio_format"].removeprefix("pcm_"))
        self.go(self._read())

    async def _close(self) -> None:
        if self.ws is not None:
            await self.ws.close()

    async def _send(self, **event) -> None:
        await self.ws.send(json.dumps(event))

    async def _send_audio(self, pcm: bytes) -> None:
        await self._send(user_audio_chunk=base64.b64encode(pcm).decode())

    async def _tell(self, text: str, answer: bool) -> None:
        if answer:  # when it had nothing more to say, it tells of no interruption
            self.fresh = self.last + 1
        await self._send(type="user_message" if answer else "contextual_update", text=text)

    async def _answer(self, call_id: str, name: str, result: dict) -> None:
        await self._send(type="client_tool_result", tool_call_id=call_id, result=json.dumps(result, ensure_ascii=False),
                         is_error=not result["ok"])

    async def say(self, text: str) -> None:
        self._was_said()
        self.saying = text  # known before it is heard, or he might take it for somebody else's words
        try:
            await self.account.speak(text, self.audio.speaker)
        except BaseException:
            self.saying = ""
            raise
        self.go(self._until_heard(text))
        await self._tell(f"<said>You just said aloud: {text}</said>", answer=False)

    def hush(self) -> None:
        self.hush_t, self.fresh = time.monotonic(), math.inf

    def no_more(self, since: float, word: str) -> None:
        """After "Stop." and some other single words the agent can wait up to 7 s for the rest of the sentence, by the clock
        of the sound that it gets. So it gets all of the quiet at once, and answers 1.1 s after the word (2026-12-23).
        After "Wait." it takes 5 s even so."""
        async def quiet() -> None:
            for _ in range(QUIET_S):
                await self._send_audio(bytes(2 * MIC_RATE))
        if self.turn_t < since - 1:
            log.info("a word alone, %r: %d s of quiet for the agent", word, QUIET_S)
            self.go(quiet())

    async def _read(self) -> None:
        async for raw in self.ws:
            await self._on(json.loads(raw))
        raise ConnectionError(f"ElevenLabs ended the conversation: {self.ws.close_code} {self.ws.close_reason}")

    async def _on(self, m: dict) -> None:
        kind = m.get("type")
        ev = next((v for k, v in m.items() if k != "type" and isinstance(v, dict)), {})
        if kind == "interruption" or kind == "user_transcript" and not self.audio.shut:  # it has noticed, and has heard it all
            self.hush_t = NEVER
        if kind == "user_transcript":
            self.turn_t = time.monotonic()
        if kind == "audio":
            number, letters = int(ev["event_id"]), ev.get("alignment")
            if number > self.last:
                self.last, self.begins = number, self.audio.voice_until
            if number == self.unsaid:
                pass
            elif number >= self.dead and (number >= self.fresh or time.monotonic() - self.hush_t > HUSH_S):
                self._signs(letters)
                self.audio.speaker.say(base64.b64decode(ev["audio_base_64"]), self.rate)
        elif kind == "ping":
            await self._send(type="pong", event_id=ev["event_id"])
        elif kind == "user_transcript":
            self.heard(ev["user_transcript"])
        elif kind == "agent_response":
            text = EMOJI.sub("", ev["agent_response"])
            if UNSAID.match(text):
                log.info("he stays silent")  # the sound began 0.2 s before the words: an s of it can be heard
                self.unsaid = self.last
                self.audio.speaker.cut(self.begins)
            else:
                self.says(text)
        elif kind == "agent_response_correction":
            if self.saying:  # else he has noted himself how far he got
                self.cut_off(EMOJI.sub("", ev["corrected_agent_response"]))
        elif kind == "interruption":  # a line that was typed gives its own number, the one of the next answer
            self.dead = int(ev["event_id"])
            self.cut_off()
        elif kind == "client_tool_call":
            self.go(self.call(ev["tool_call_id"], ev["tool_name"], ev.get("parameters")))
        elif kind == "client_error":
            log.warning("ElevenLabs: %s", json.dumps(m)[:500])

    def _signs(self, letters: dict | None) -> None:
        """A piece of his voice tells the time of each letter, also of the signs, which it does not say. Beside a move that he
        was asked for a sign is one thing too many: "Nodding. 👍" were two nods (2026-12-24)."""
        from_now = max(0.0, self.audio.voice_until - time.monotonic())
        for c, ms in zip(letters["chars"], letters["char_start_times_ms"]) if letters else ():
            if c in SIGNS and not self.acts:
                self.hands.show(c, from_now + ms / 1000)


async def read_along(audio: Audio, words: Callable[[str, bool], None], needed: Callable[[], bool],
                     ready: Callable[[bool], None] = lambda _: None) -> None:
    """Tell `words` what somebody has said so far, again and again while they talk, also while he does; every pause of
    0.3 s (True) begins a new utterance. Ends when it is not `needed` any more, and raises when ElevenLabs does. `ready` is
    told when it begins to hear and when it does not any more."""
    mic: asyncio.Queue[bytes] = asyncio.Queue()
    for chunk in list(audio.open_ring)[-25:]:  # what is being said just now, while the connection opens
        mic.put_nowait(chunk)
    audio.open_listeners.append(mic.put_nowait)
    how = urlencode({"model_id": EARS, "audio_format": f"pcm_{MIC_RATE}", "language_code": "en",
                     "commit_strategy": "vad", "vad_silence_threshold_secs": 0.3})

    async def listen() -> None:
        while needed():
            pcm = b"".join([await mic.get() for _ in range(3)])
            await ws.send(json.dumps({"message_type": "input_audio_chunk", "commit": False, "sample_rate": MIC_RATE,
                                      "audio_base_64": base64.b64encode(pcm).decode()}))
        await ws.close()

    try:
        async with connect(f"{API.replace('http', 'ws', 1)}/v1/speech-to-text/realtime?{how}",
                           additional_headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}, open_timeout=5,
                           ping_interval=2, ping_timeout=2, compression=None) as ws:  # a lost "stop" is soon noticed
            listening = asyncio.create_task(listen())
            try:
                async for raw in ws:
                    m = json.loads(raw)
                    if m.get("error"):
                        raise RuntimeError(f"ElevenLabs {m.get('message_type')}: {m['error']}")
                    if m.get("message_type") == "session_started":
                        ready(True)
                    if text := (m.get("text") or "").strip():
                        words(text, m["message_type"].startswith("committed"))
            finally:
                listening.cancel()
                await asyncio.gather(listening, return_exceptions=True)
    finally:
        ready(False)
        audio.open_listeners.remove(mic.put_nowait)
