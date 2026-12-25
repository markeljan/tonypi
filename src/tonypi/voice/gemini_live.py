"""Google's live voice, for when neither ElevenLabs nor ChatGPT can be reached.

One WebSocket: 16 kHz in, 24 kHz out, the tools called in between. It needs GEMINI_API_KEY.
"""

from __future__ import annotations

import asyncio
import logging
import os

from google.genai import types

from tonypi.agent.gemini_brain import make_beta_client
from tonypi.voice.audio import MIC_RATE
from tonypi.voice.talk import TOOLS, Talk

log = logging.getLogger("tonypi.voice.gemini")

VOICE = os.environ.get("TONYPI_GEMINI_VOICE", "Algenib")  # low and gravelly, the nearest to the bear
OUT_RATE = 24_000
PAUSE_S = 1.0  # it does not say when somebody has finished speaking: this long without a new word


def live_config(prompt: str) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO], system_instruction=prompt,
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(
            name=t.name, description=t.description, parameters_json_schema=t.schema) for t in TOOLS.values()])],
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))),
        input_audio_transcription=types.AudioTranscriptionConfig(custom_vocabulary=["Teddy", "Tony"]),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()))


class GeminiTalk(Talk):
    def __init__(self, brain, route, client=None) -> None:
        super().__init__(brain, route)
        self.client = client or make_beta_client()
        self.line = self.session = None
        self.words = ""  # what somebody is saying
        self.answer = ""  # what he is saying
        self._pause: asyncio.TimerHandle | None = None

    async def _open(self, prompt: str) -> None:
        self.line = self.client.aio.live.connect(model=self.route.model, config=live_config(prompt))
        self.session = await self.line.__aenter__()
        self.go(self._read())

    async def _close(self) -> None:
        if self.session is not None:
            await self.line.__aexit__(None, None, None)

    async def _send_audio(self, pcm: bytes) -> None:
        await self.session.send_realtime_input(audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={MIC_RATE}"))

    async def _tell(self, text: str, answer: bool, about: str = "") -> None:
        if answer:
            await self.session.send_realtime_input(text=text)
        else:
            await self.session.send_client_content(turns=types.UserContent(text), turn_complete=False)

    async def _answer(self, call_id: str, name: str, result: dict) -> None:
        await self.session.send_tool_response(function_responses=[types.FunctionResponse(id=call_id, name=name,
                                                                                         response=result)])

    async def say(self, text: str) -> None:
        await self._tell(f"Say exactly these words aloud now, and nothing else: {text}", answer=True)

    async def _read(self) -> None:
        while True:
            async for m in self.session.receive():  # one answer, then the next
                self._on(m)

    def _on(self, m: types.LiveServerMessage) -> None:
        if m.go_away:
            log.info("Google ends this conversation in %s: starting another at the next pause", m.go_away.time_left)
            self.go(self._move_on())
        if m.tool_call:
            self._heard()
            for c in m.tool_call.function_calls or []:
                self.go(self.call(c.id or "", c.name or "", c.args))
        if not (c := m.server_content):
            return
        if c.input_transcription and c.input_transcription.text:
            self.words += c.input_transcription.text
            self.hearing(self.words)
            if self._pause:
                self._pause.cancel()
            self._pause = asyncio.get_running_loop().call_later(PAUSE_S, self._heard)
        for part in (c.model_turn.parts or []) if c.model_turn else []:
            if part.inline_data and part.inline_data.data:
                self._heard()
                self.audio.speaker.say(part.inline_data.data, OUT_RATE)
        if c.output_transcription and c.output_transcription.text:
            self.answer += c.output_transcription.text
        if c.interrupted:
            answer, self.answer = self.answer, ""
            self.cut_off(answer or None)
        elif (c.generation_complete or c.turn_complete) and self.answer:
            answer, self.answer = self.answer, ""
            self.says(answer)

    def _heard(self) -> None:
        words, self.words = self.words, ""
        if words.strip():
            self.heard(words)

    async def _move_on(self) -> None:
        """The words said so far are in the memory, so the next conversation carries on from here."""
        await self.hub.pause(20)
        self.over.set()
