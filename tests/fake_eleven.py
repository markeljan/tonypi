"""ElevenLabs as far as he uses it: the REST calls through a mock transport, the conversation and the second pair of ears
over real WebSockets."""
import asyncio
import base64
import json
import re

import httpx2
import numpy as np
from websockets.asyncio.server import serve

LOUD = 1000


def pcm(seconds: float, rate: int = 24_000, level: int = 3000) -> bytes:
    return np.full(int(seconds * rate), level, np.int16).tobytes()


class FakeEleven:
    def __init__(self) -> None:
        self.voices = [{"voice_id": "clone", "name": "Teddy", "category": "cloned"},
                       {"voice_id": "other", "name": "Rachel", "category": "premade"},
                       {"voice_id": "bear", "name": "Teddy the bear", "category": "generated"}]
        self.agents: dict[str, dict] = {}
        self.tools: dict[str, dict] = {}
        self.requests: list[str] = []  # "METHOD path"
        self.read_out: list[str] = []  # what the plain text-to-speech was given
        self.down = False
        self.refuses = "nothing"  # a method: "PATCH"
        self.got: list[dict] = []  # events from the robot, audio left out
        self.prompt = ""
        self.heard_s = 0.0  # loud audio
        self.patience_s = 0.19  # so much quiet and it is his turn, by the clock of the sound
        self.answers: list = []  # one coroutine function per utterance: async def answer(fake)
        self.saying = ""  # the words that are being said while the microphone is loud, for the second pair of ears
        self.told = ""  # ... that reached him in words: he answers those, too, and nobody tells what he heard
        self.number = 0  # of his newest answer
        self.asked = 0  # so many tools
        self.words_first = False  # they come before the sound
        self.ears: list = []  # their connections
        self.reads_after_s = 0.0  # ... and so much later than they could they tell what was said
        self.ws = None
        self.http = httpx2.AsyncClient(base_url="http://eleven", transport=httpx2.MockTransport(self._rest))

    # ---- REST ----------------------------------------------------------------------------------------------------

    def _rest(self, r: httpx2.Request) -> httpx2.Response:
        path = r.url.path
        self.requests.append(f"{r.method} {path}")
        if self.down:
            raise httpx2.ConnectError("no route to host")
        if r.method == self.refuses:
            return httpx2.Response(422, text="this is not how a tool looks")
        body = json.loads(r.content) if r.content else {}
        name = path.rsplit("/", 1)[-1]
        if path == "/v2/voices":
            return httpx2.Response(200, json={"voices": [v for v in self.voices if "teddy" in v["name"].lower()]})
        if path.startswith("/v1/text-to-speech/"):
            self.read_out.append(body["text"])
            return httpx2.Response(200, content=pcm(0.1))
        if path == "/v1/convai/conversation/get-signed-url":
            if r.url.params["agent_id"] not in self.agents:
                return httpx2.Response(404, text="no such agent")
            n = self.requests.count("GET /v1/convai/conversation/get-signed-url")
            return httpx2.Response(200, json={"signed_url": f"ws://127.0.0.1:{self.port}/?conversation_signature={n}"})
        if "conversation_config" in body and body["conversation_config"]["agent"]["prompt"]["llm"] == "gone":
            return httpx2.Response(422, text="no such model")
        if m := re.fullmatch(r"/v1/convai/(agents|tools)(/create)?", path):
            kind = self.agents if m[1] == "agents" else self.tools
            if r.method == "GET":  # one a page, the newest first; a search finds nothing, like the real one
                rows = [] if "search" in r.url.params else [{"agent_id": i, "name": a["name"]} for i, a in kind.items()][::-1]
                n = int(r.url.params.get("cursor", 0))
                return httpx2.Response(200, json={"agents": rows[n:n + 1], "has_more": n + 1 < len(rows),
                                                  "next_cursor": str(n + 1)})
            key = f"{m[1]}_{len(kind) + 1}"
            kind[key] = body
            return httpx2.Response(200, json={"agent_id": key, "id": key})
        kind = self.agents if "/agents/" in path else self.tools
        if name not in kind:
            return httpx2.Response(404, text="not found")
        if r.method == "PATCH":
            kind[name] = {**kind[name], **body}
        return httpx2.Response(200, json=kind[name])

    # ---- a conversation --------------------------------------------------------------------------------------------

    async def __aenter__(self) -> "FakeEleven":
        self.server = await serve(self._talk, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_) -> None:
        self.server.close()

    async def _talk(self, ws) -> None:
        if ws.request.path.startswith("/v1/speech-to-text/realtime?"):
            return await self._read_along(ws)
        self.ws, quiet, speaking = ws, 0.0, False
        first = json.loads(await ws.recv())
        assert first["type"] == "conversation_initiation_client_data"
        self.prompt = first["conversation_config_override"]["agent"]["prompt"]["prompt"]
        await self.send("conversation_initiation_metadata", conversation_id="c1", agent_output_audio_format="pcm_24000",
                        user_input_audio_format="pcm_16000")
        async for raw in ws:
            m = json.loads(raw)
            if "user_audio_chunk" not in m:
                self.got.append(m)
                if m["type"] == "user_message" and m["text"].partition(" <senses>")[0] == self.saying and self.answers:
                    self.told = self.saying
                    asyncio.create_task(self.answers.pop(0)(self))
                continue
            x = np.frombuffer(base64.b64decode(m["user_audio_chunk"]), np.int16)
            if np.abs(x).max() > LOUD:
                self.heard_s, quiet, speaking = self.heard_s + len(x) / 16_000, 0.0, True
            elif speaking and (quiet := quiet + len(x) / 16_000) >= self.patience_s:
                speaking = False
                if self.answers:
                    asyncio.create_task(self.answers.pop(0)(self))

    async def _read_along(self, ws) -> None:
        """A word takes 0.3 s to say and is known 0.15 s later."""
        async def tell(**m) -> None:
            await asyncio.sleep(self.reads_after_s)
            await ws.send(json.dumps(m))
        self.ears.append(ws)
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "e1"}))
        loud = quiet = 0.0
        async for raw in ws:
            m = json.loads(raw)
            assert m["message_type"] == "input_audio_chunk" and m["sample_rate"] == 16_000 and not m["commit"]
            x = np.frombuffer(base64.b64decode(m["audio_base_64"]), np.int16)
            if np.abs(x).max() > LOUD:
                loud, quiet = loud + len(x) / 16_000, 0.0
                words = self.saying.split()[:int((loud - 0.15) / 0.3)] if loud > 0.15 else []
                asyncio.create_task(tell(message_type="partial_transcript", text=" ".join(words)))
            elif loud and (quiet := quiet + len(x) / 16_000) >= 0.3:
                loud = 0.0
                asyncio.create_task(tell(message_type="committed_transcript", text=self.saying))

    async def send(self, kind: str, **ev) -> None:
        await self.ws.send(json.dumps({"type": kind, f"{kind}_event": ev}))

    async def hears(self, text: str) -> None:
        """The agent tells the words only when the turn is over."""
        if text != self.told:
            await self.send("user_transcript", user_transcript=text)

    async def speaks(self, text: str, seconds: float = 0.2, event_id: int = 0, rest_s: float = 0, written_s: float = 0) -> None:
        """Every answer has a number of its own, higher than the one before. The words come after the first piece of the
        sound, and then there is more of it; or before all of it (`words_first`), which is usual after a call. Each piece
        tells the times of its own letters. written_s: so long the model goes on writing after that first piece."""
        event_id = self.number = event_id or self.number + 1
        ms, n = (seconds + rest_s) * 1000 / len(text), round(len(text) * seconds / (seconds + rest_s))

        async def sounds(letters: str, seconds: float) -> None:
            await self.send("audio", audio_base_64=base64.b64encode(pcm(seconds)).decode(), event_id=event_id, alignment={
                "chars": list(letters), "char_start_times_ms": [i * ms for i in range(len(letters))],
                "char_durations_ms": [ms] * len(letters)})
        if not self.words_first:
            await sounds(text[:n], seconds)
            await asyncio.sleep(written_s)
        await self.send("agent_response", agent_response=text, event_id=event_id)
        if self.words_first:
            await sounds(text[:n], seconds)
        if rest_s:
            await sounds(text[n:], rest_s)

    async def calls(self, name: str, timeout: float = 5, **args) -> dict:
        """Use one of his tools and wait for its answer."""
        self.asked += 1
        call = f"call{self.asked}"
        await self.ws.send(json.dumps({"type": "client_tool_call", "client_tool_call": {
            "tool_name": name, "tool_call_id": call, "parameters": args, "event_id": 1}}))
        for _ in range(int(timeout / 0.01)):
            for m in self.got:
                if m.get("tool_call_id") == call:
                    return {**m, "result": json.loads(m["result"])}
            await asyncio.sleep(0.01)
        raise AssertionError(f"{name} was not answered")
