"""The microphone and the loudspeaker without a sound card."""
import asyncio
import subprocess
import sys
import time

import numpy as np
import pytest
from conftest import until

from tonypi.voice import audio
from tonypi.voice.audio import MIC_CHUNK, OUT_BYTES, Audio, Speaker


def chunk(level: int) -> bytes:
    return np.full(MIC_CHUNK, level, np.int16).tobytes()


def level(b: bytes) -> int:
    return int(np.frombuffer(b, np.int16)[0])


# ---- his voice ------------------------------------------------------------------------------------------------------

def test_speech_is_queued_at_the_rate_of_the_card_and_counted_until_it_has_been_heard():
    s = Speaker()
    t = time.monotonic()
    s.say(np.array([100, 300], np.int16).tobytes(), 24_000)
    s.say(np.array([500], np.int16), 24_000)
    assert np.frombuffer(s.next(), np.int16)[:6].tolist() == [50, 100, 200, 300, 400, 500]  # no step between the pieces
    assert s.next() == bytes(OUT_BYTES)  # silence keeps the card busy
    s.say(np.full(48_000, 900, np.int16))
    assert s.until == pytest.approx(t + 1 + audio.SPEAKER_S, abs=0.05) and s.spoken_s == pytest.approx(1, abs=0.01)
    s.cut()
    assert s.next() == bytes(OUT_BYTES) and s.until < time.monotonic() + 0.2


def test_a_live_source_never_plays_late_and_its_silence_is_not_speech():
    s = Speaker()
    s.stream(np.zeros(48_000, np.int16))
    assert s.until < 0
    for _ in range(5):
        s.stream(np.full(48_000, 1000, np.int16))  # it comes in five times as fast as it can be played
    assert len(s.live) == audio.STREAM_BEHIND_S * 48_000 * 2
    s.say(np.full(960, 500, np.int16))  # both at once are mixed
    assert level(s.next()) == 1500 and level(s.next()) == 1000


def test_the_speaker_keeps_a_dead_or_hanging_card_from_silencing_him(monkeypatch, tmp_path):
    heard = tmp_path / "heard.raw"
    copy = "import sys, os\nf = open(sys.argv[1], 'ab', 0)\nwhile b := os.read(0, 1920): f.write(b)"
    cards = [["false"], ["sleep", "60"], [sys.executable, "-c", copy, str(heard)]]
    monkeypatch.setattr(Speaker, "open", staticmethod(lambda: subprocess.Popen(cards.pop(0), stdin=subprocess.PIPE)))
    monkeypatch.setattr(audio, "STALL_S", 0.3)
    real = time.sleep
    monkeypatch.setattr(audio.time, "sleep", lambda s: real(min(s, 0.02)))
    s = Speaker()
    s.start()
    until(lambda: s.starts == 3, 10)
    until(lambda: not s.gone and s.failures == 0)
    s.say(np.full(4800, 1234, np.int16))
    until(lambda: heard.exists() and b"\xd2\x04" * 4800 in heard.read_bytes(), 5)


def test_without_a_sound_card_the_loudspeaker_is_gone_until_it_is_back(monkeypatch):
    card = ["false"]
    monkeypatch.setattr(Speaker, "open", staticmethod(lambda: subprocess.Popen(card, stdin=subprocess.PIPE)))
    real = time.sleep
    monkeypatch.setattr(audio.time, "sleep", lambda s: real(min(s, 0.02)))
    s = Speaker()
    assert not s.gone
    s.start()
    until(lambda: s.gone, 5)
    card[:] = ["sh", "-c", "exec cat > /dev/null"]
    until(lambda: not s.gone, 5)


# ---- the microphone -------------------------------------------------------------------------------------------------

def test_he_does_not_hear_himself():
    async def run():
        a, heard = Audio(), []
        a.mic_listeners.append(heard.append)
        a.on_chunk(chunk(7))
        a.speaker.say(np.full(480, 1000, np.int16))
        a.on_chunk(chunk(8))
        a.speaker.until -= 10
        a.on_chunk(chunk(9))
        assert [level(b) for b in heard] == [7, 0, 9] and [level(await a.next_chunk()) for _ in range(3)] == [7, 0, 9]
    asyncio.run(run())


def test_held_words_are_replayed_when_the_session_is_there_without_long_silences():
    async def run():
        a = Audio()
        for _ in range(3):
            a.on_chunk(chunk(5000))  # "Teddy," just before he was woken
        a.start_hold()
        for x in [0] * 30 + [7000] * 2:
            a.on_chunk(chunk(x))
        assert a.replaying and a.mic_q.qsize() == 35  # what the starting session gets meanwhile: silence at the end
        a.release_hold(speed=10)
        assert a.mic_q.qsize() == 1  # the old audio is gone; one chunk wakes a session that waits for the live mic
        out = [level(await a.next_chunk()) for _ in range(3 + 10 + 2)]
        assert out == [5000] * 3 + [0] * 10 + [7000] * 2  # 20 of the 30 silent chunks are skipped
        a.on_chunk(chunk(42))
        assert [level(await a.next_chunk()) for _ in range(1)] == [42]  # live again, in order
    asyncio.run(run())


def test_the_noise_of_a_microphone_at_full_gain_counts_as_silence():
    async def run():
        a = Audio()
        a.start_hold()
        for x in [800] * 40 + [9000] * 3 + [800] * 40:
            a.hold.append(chunk(x))
        a.release_hold(speed=10)
        a.mic_q.put_nowait(chunk(1))
        out = []
        while not out or out[-1] != 1:
            out.append(level(await a.next_chunk()))
        assert out == [800] * 10 + [9000] * 3 + [800] * 10 + [0, 1]
    asyncio.run(run())


def test_a_session_already_waiting_for_the_microphone_gets_the_held_words():
    async def run():
        a = Audio()
        a.ring.append(chunk(5000))
        a.start_hold()
        waiting = asyncio.create_task(a.next_chunk())
        await asyncio.sleep(0.01)
        assert not waiting.done()
        a.hold.append(chunk(6000))
        a.release_hold()
        assert level(await asyncio.wait_for(waiting, 1)) == 0
        assert [level(await asyncio.wait_for(a.next_chunk(), 1)) for _ in range(2)] == [5000, 6000]
    asyncio.run(run())


def test_a_replay_can_begin_with_a_moment_of_silence():
    async def run():
        a = Audio()
        a.ring.append(chunk(5000))
        a.start_hold()
        a.release_hold(lead=3)
        assert [level(await a.next_chunk()) for _ in range(4)] == [0, 0, 0, 5000]
    asyncio.run(run())


def test_words_a_session_left_behind_are_not_replayed_into_the_next():
    a = Audio()
    a.ring.append(chunk(111))
    a.start_hold()
    a.release_hold = lambda **kw: None
    a.hold_released = True  # the session ended before it had read them
    a.ring.clear()
    a.ring.append(chunk(444))
    a.start_hold()
    assert [level(b) for b in a.hold] == [444] and not a.hold_released


def test_tests_can_speak_into_the_microphone():
    a, heard = Audio(), []
    a.mic_listeners.append(heard.append)
    a.inject.extend(chunk(3) + chunk(4)[:100])
    for _ in range(3):
        a.on_chunk(chunk(9))
    assert [level(b) for b in heard] == [3, 4, 9] and heard[1][100:] == bytes(MIC_CHUNK * 2 - 100)
