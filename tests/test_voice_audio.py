"""The microphone and the loudspeaker without a sound card."""
import asyncio
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import until

from tonypi.voice import audio
from tonypi.voice.audio import (
    CHUNK_S,
    LOUDEST,
    MIC_CHUNK,
    MIC_RATE,
    NORMAL,
    OUT_BYTES,
    Audio,
    Speaker,
    drain,
    hiss,
    rms,
)
from tonypi.voice.echo import PIECE, SILENCE, Echo, Follower, Gate, others_since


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
    here = s.until
    s.say(np.full(48_000, 700, np.int16))
    s.cut(here)  # only what came last
    assert len(s.queue) == pytest.approx(2 * 48_000, abs=500) and s.until == here and not s.cuts
    s.cut()
    assert s.next() == bytes(OUT_BYTES) and s.until < time.monotonic() + 0.2 and s.cuts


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


def talk(seconds: float, rate: int, pitch: float, loud: float, seed: int) -> np.ndarray:
    """Something like speech: a buzz whose pitch wanders, in syllables."""
    rng, t = np.random.default_rng(seed), np.arange(int(seconds * rate)) / rate
    syllables = np.arange(0, seconds + 0.2, 0.15)
    turn = 2 * np.pi * np.cumsum(np.interp(t, syllables, pitch * rng.uniform(0.8, 1.25, len(syllables)))) / rate
    buzz = sum(np.sin(k * turn + k) / k for k in range(1, 25))
    return buzz * loud * np.interp(t, syllables, rng.choice([0, 0.3, 0.8, 1], len(syllables)))


def room(played: np.ndarray, late: int = 6, walls: int = 1) -> np.ndarray:
    """What comes back of it at 16 kHz: `late` pieces of 20 ms later, with the echo of a room, in a room that hums. walls:
    which room, or how he is held in it."""
    rng = np.random.default_rng(walls)
    walls = rng.normal(0, 0.02, 2400) * np.exp(-np.arange(2400) / 500)
    walls[:60:20] = 0.7, *rng.uniform(-0.3, 0.3, 2)
    heard = np.convolve(np.convolve(played, Echo.LOW_PASS, "same")[::3], walls)[:len(played) // 3]
    return np.concatenate((np.zeros(late * MIC_CHUNK), heard))[:len(heard)] + rng.normal(0, 60, len(heard))


def through(echo: Echo, mic: np.ndarray, played: np.ndarray, late=lambda i: 0) -> np.ndarray:
    """The pieces go in as they do on the robot. late(i): how many pieces the loudspeaker's side is behind just then."""
    out, given = [], 0
    echo.clean(np.random.default_rng(6).normal(0, 60, MIC_CHUNK).astype(np.int16).tobytes(), False)  # it was there before him
    pieces = played.clip(-32768, 32767).astype(np.int16).reshape(-1, OUT_BYTES // 2)
    for i, m in enumerate(mic.clip(-32768, 32767).astype(np.int16).reshape(-1, MIC_CHUNK)):
        while given <= i - late(i):
            echo.given.append(pieces[given].tobytes())
            given += 1
        out.append(np.frombuffer(echo.clean(m.tobytes(), True), np.int16))
    return np.concatenate(out).astype(float)


def db(x: np.ndarray, than: np.ndarray) -> float:
    return 10 * np.log10(np.mean(x ** 2) / np.mean(than ** 2))


def test_his_own_voice_is_taken_out_and_somebody_elses_is_not():
    his, quiet = talk(10, 48_000, 110, 5000, seed=1), np.random.default_rng(2).normal(0, 60, 1000)
    mic = room(his)
    assert db(mic, quiet) > 25  # he is far louder than the room
    assert db(through(Echo(Speaker().given), mic, his), quiet) < 0  # not even his first word ever comes through
    # the two sides are hardly ever punctual, and one of them stands still now and then
    assert db(through(Echo(Speaker().given), mic, his, lambda i: i % 3 if i < 100 else 1 + i % 2), quiet) < 0

    sarah, at = np.zeros(len(mic)), slice(6 * MIC_RATE, 7 * MIC_RATE)
    sarah[at] = talk(1, MIC_RATE, 210, 700, seed=9)
    assert db(sarah[at], mic) < -10
    left = through(Echo(Speaker().given), mic + sarah, his)
    behind = [left[at.start + Follower.LATE + n * MIC_CHUNK:at.stop + Follower.LATE + n * MIC_CHUNK]
              for n in range(Gate.BACK + 1)]
    assert min(db(heard - sarah[at], sarah[at]) for heard in behind) < -6  # from the beginning, although it had to open
    assert db(left[at.stop + 2 * MIC_RATE:], quiet) < 0  # ... and then it closes again


def test_whoever_answers_right_after_him_is_heard_at_once():
    his, silent = talk(4, 48_000, 110, 5000, seed=1), np.zeros(2 * 48_000)
    mic = room(np.concatenate((his, silent)))
    answer = slice(int(4.6 * MIC_RATE), int(5.6 * MIC_RATE))
    mic[answer] += talk(1, MIC_RATE, 210, 700, seed=9)
    left = through(Echo(Speaker().given), mic, np.concatenate((his, silent)))[Follower.LATE:]
    assert db(left[answer] - mic[answer], mic[answer]) < -20


def test_he_does_not_hear_himself_when_somebody_turns_him_while_he_talks():
    his, quiet = talk(12, 48_000, 110, 5000, seed=2), np.random.default_rng(2).normal(0, 60, 1000)
    mic, t = room(his), np.arange(12 * MIC_RATE) / MIC_RATE
    for n in range(2, 7):  # another way back to him every two seconds
        turn = np.clip((t - 2 * n + 2) / 0.3, 0, 1)
        mic = (1 - turn) * mic + turn * room(his, walls=n)
    assert db(through(Echo(Speaker().given), mic, his), quiet) < 0
    sarah, at = np.zeros(len(mic)), slice(9 * MIC_RATE, 10 * MIC_RATE)
    sarah[at] = talk(1, MIC_RATE, 210, 3000, seed=9)
    left = through(Echo(Speaker().given), mic + sarah, his)
    assert db(left[at], quiet) > 20 and db(left[:8 * MIC_RATE], quiet) < 0  # whoever holds him can still be heard


def test_what_the_way_from_the_loudspeaker_has_become_is_learned_in_a_tenth_of_a_second():
    his, follower = talk(3, 48_000, 110, 5000, seed=1), Follower()
    was, now = room(his), room(his, walls=2)
    left = np.concatenate([follower(now[i:i + PIECE] - was[i:i + PIECE], was[i:i + PIECE])[0].copy()
                           for i in range(0, len(was), PIECE)])
    assert db((now - was)[MIC_RATE:2 * MIC_RATE], now[MIC_RATE:2 * MIC_RATE]) > -8  # the first filter is far off
    assert db(left[MIC_RATE:2 * MIC_RATE], now[MIC_RATE:2 * MIC_RATE]) < -14
    sound = np.random.default_rng(3).normal(0, 500, (30, PIECE)).astype(np.float32)
    for piece in sound[:10]:
        follower.silence(piece)
    same = np.concatenate([follower(piece, 0 * piece)[0].copy() for piece in sound[10:]])  # nothing of him: it only waits
    at = 10 * PIECE - Follower.LATE
    assert np.abs(same - sound.ravel()[at:at + len(same)]).max() < 0.1


def test_he_learns_the_way_again_when_the_sound_card_begins_anew():
    his, quiet = talk(12, 48_000, 110, 5000, seed=1), np.random.default_rng(2).normal(0, 60, 1000)
    early, late = room(his, late=5), room(his, late=9)
    echo, half = Echo(Speaker().given), 6 * MIC_RATE
    left = through(echo, np.concatenate((early[:half], late[half:])), his)
    assert echo.filter.lessons < 300 and db(left[-3 * MIC_RATE:], quiet) < 0


def test_a_soft_hiss_teaches_him_the_room_before_he_says_a_word():
    word, soft = talk(1, 48_000, 110, 5000, seed=1), audio.hiss().astype(float)
    assert db(soft, word) < -15 and np.abs(soft[:480]).max() < 100  # it does not begin with a click

    def left_of_it(before: np.ndarray) -> float:
        echo, both = Echo(Speaker().given), np.concatenate((before, np.zeros(48_000), word))
        echo.gate = lambda left, *_: left
        mic = room(both)
        return db(through(echo, mic, both)[-MIC_RATE:], mic[-MIC_RATE:])
    assert left_of_it(np.zeros(0)) > -6 and left_of_it(soft) < -16


def test_he_hisses_once_whenever_the_sound_card_was_opened():
    a, now = Audio(), time.monotonic()
    a.on_chunk(chunk(3))
    assert not a.talking and not a.speaker.queue  # neither of the two is there yet
    a.mic_starts = a.speaker.starts = 1
    a.on_chunk(chunk(3))
    assert a.talking and a.speaker.until - now == pytest.approx(audio.HISS_S, abs=0.3)
    a.speaker.cut()
    a.on_chunk(chunk(3))
    assert not a.speaker.queue
    a.speaker.starts, a.echo.filter.lessons = 2, 500  # it was pulled out and is back
    a.on_chunk(chunk(3))
    assert not a.speaker.queue  # not while somebody talks with him
    a.speaker.until -= 2 * audio.HISS_AFTER_S
    a.on_chunk(chunk(3))
    assert a.speaker.queue and not a.echo.filter.lessons


def test_a_microphone_that_he_is_too_loud_for_is_turned_down(monkeypatch):
    gains = []
    monkeypatch.setattr(audio, "mic_gain", lambda db: gains.append(db) or True)

    async def run():
        a = Audio()
        a.mic_db, a.louder = 17, 5.0
        for _ in range(20):
            a.on_chunk(chunk(32_767))  # a bang in the room is not his voice
        a.speaker.until = time.monotonic() + 60
        for _ in range(9):
            a.on_chunk(chunk(-32_768))
        await asyncio.sleep(0.05)
        assert not gains
        a.on_chunk(chunk(32_767))
        await asyncio.to_thread(until, lambda: a.clipped == 0)
        assert gains == [13] and a.mic_db == 13 and a.louder == pytest.approx(5.0 * 10 ** 0.2)
        monkeypatch.setattr(audio, "mic_gain", lambda db: gains.append(db))  # another card: it cannot be
        for _ in range(30):
            a.on_chunk(chunk(32_767))
        await asyncio.to_thread(until, lambda: len(gains) == 2)
        assert a.mic_db == 13 and a.louder == pytest.approx(5.0 * 10 ** 0.2)
    asyncio.run(run())


def test_the_two_sides_find_each_other_again():
    speaker, echo = Speaker(), None
    for n in range(40):  # the loudspeaker is open long before the microphone
        speaker.given.append(bytes([n]) * OUT_BYTES)
    echo = Echo(speaker.given)
    for n in range(40, 100):
        speaker.given.append(bytes([n]) * OUT_BYTES)
        echo.clean(bytes(MIC_CHUNK * 2), False)
    assert len(speaker.given) in (Echo.LAG, Echo.LAG - 1)
    speaker.given.clear()  # aplay stood still
    assert echo._beside() == SILENCE
    for n in range(10):
        speaker.given.append(bytes([n]) * OUT_BYTES)
        echo._beside()
    assert len(speaker.given) in (Echo.LAG, Echo.LAG - 1)


def test_who_talks_over_him_is_heard_from_the_first_word():
    async def run():
        a, open_mic = Audio(), []
        a.open_listeners.append(open_mic.append)
        rng = np.random.default_rng(3)
        a.speaker.until = time.monotonic() + 60  # he talks and talks
        a.on_chunk(chunk(0))
        assert a.began_t > time.monotonic() - 1
        for i in range(60):  # one second, the second half of it with somebody else in it
            a.on_chunk(rng.normal(0, 3000 if i >= 30 else 60, MIC_CHUNK).astype(np.int16).tobytes())
        assert not any(any(a.mic_q.get_nowait()) for _ in range(a.mic_q.qsize())) and not any(map(any, a.ring))
        assert rms(open_mic[-1]) > 1000 and rms(open_mic[20]) < 100
        a.let_in(1.0, speed=50)
        a.on_chunk(rng.normal(0, 3000, MIC_CHUNK).astype(np.int16).tobytes())  # and goes on
        assert a.talking and a.replaying and a.let_in_t > a.began_t
        got = [await a.next_chunk() for _ in range(51)]
        assert got == list(a.open_ring)[-51:]  # the last second and the rest, the soft pieces too
        assert not any(any(b) for b in a.ring)  # nobody else hears himself
    asyncio.run(run())


def test_since_when_is_somebody_else_talking():
    assert others_since([]) == others_since([True] * 5) == 0  # what he leaves behind looks like somebody now and then
    assert others_since([True] * 6) == 6 + Gate.BACK
    assert others_since([True] * 2 + [False] * 30, quiet=3) == 2 + Gate.BACK  # he had finished: that was somebody else
    assert others_since([False] * 70 + [True] * 6) == 76 + Gate.BACK  # "yes", a second ago
    assert others_since([False] * 80 + [True] * 6) == 0
    assert others_since([True] * 6 + [False] * 20 + [True] * 9 + [False] * 30 + [True] * 9) == 35 + Gate.BACK


def test_who_answers_his_last_word_is_heard_without_a_gap():
    async def run():
        a, rng = Audio(), np.random.default_rng(4)

        def hears(pieces, level):
            for _ in range(pieces):
                a.on_chunk(rng.normal(0, level, MIC_CHUNK).astype(np.int16).tobytes())
        hears(3, 30)
        a.speaker.until = time.monotonic() + 60
        hears(60, 30)
        a.speaker.until = time.monotonic() - 0.1  # his last word was 0.1 s ago, the room still rings
        assert a.talking and not a.others_s()
        hears(4, 3000)
        assert a.talking and 0.1 < a.others_s() < 0.25
        a.let_in(a.others_s(), speed=50)
        assert len(a.hold) == round(a.others_s() / CHUNK_S)
        while a.replaying:
            await a.next_chunk()
        hears(3, 3000)
        assert a.talking and all(any(a.mic_q.get_nowait()) for _ in range(3))
        a.speaker.until = time.monotonic() + 60  # he goes on talking
        hears(3, 3000)
        assert not any(any(a.mic_q.get_nowait()) for _ in range(3))
    asyncio.run(run())


def test_neither_his_servos_nor_the_question_before_are_somebody_who_answers():
    a, rng = Audio(), np.random.default_rng(5)

    def hears(pieces, level):
        for _ in range(pieces):
            a.on_chunk(rng.normal(0, level, MIC_CHUNK).astype(np.int16).tobytes())
    hears(60, 30)
    hears(50, 3000)  # the question
    a.speaker.until = time.monotonic() + 60
    hears(20, 30)
    a.whirrs = True
    hears(20, 3000)
    hears(10, 30)
    a.whirrs = False
    hears(5, 30)
    a.speaker.until = time.monotonic() - 0.1
    hears(3, 30)
    assert a.talking and not a.others_s()
    hears(4, 3000)
    assert 0.1 < a.others_s() < 0.25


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


def test_a_tune_goes_on_beside_his_words():
    a = Audio()
    s, n = a.speaker, OUT_BYTES // 2

    def played() -> np.ndarray:
        return np.frombuffer(s.next(), np.int16)
    s.play(np.full(100 * n, 10_000, np.int16))
    assert (played() == 3000).all() and a.sounds and not a.talking
    s.say(np.full(3 * n, 2000, np.int16))
    assert (np.diff(played().astype(int)) <= 0).all()
    assert (abs(played() - 3500) < 3).all()  # softer while he talks
    s.cut()
    assert a.sounds and 1499 <= played().min() < played().max() < 2000  # it swells slowly
    for _ in range(20):
        last = played()
    assert last[-1] == 3000
    heard = []
    a.mic_listeners.append(lambda chunk: heard.append(any(chunk)))
    a.on_chunk(np.full(320, 3000, np.int16).tobytes())
    s.end_tune()
    assert played()[0] == 3000 and played().max() == 0
    s.until, s.tune_until = s.until - 2, s.tune_until - 2
    for _ in range(40):  # as long as a room may ring
        a.on_chunk(np.full(320, 3000, np.int16).tobytes())
    assert not heard[0] and heard[-1] and not a.sounds


def test_he_talks_softer_and_louder():
    a = Audio()
    s, n = a.speaker, OUT_BYTES // 2

    def played(level: int) -> int:
        s.say(np.full(n, level, np.int16))
        return int(np.frombuffer(s.next(), np.int16)[0])
    assert played(4000) == 4000 and played(-20_000) == -20_000
    s.percent = 25
    assert played(4000) == 2000 and played(-20_000) == -10_000
    s.percent = LOUDEST
    assert played(4000) == 8000 and played(-10_000) == -20_000
    tops = [played(level) for level in (11_000, 14_000, 17_000, 20_000)]  # bent, not cut off
    assert 20_000 < tops[0] < tops[1] < tops[2] < tops[3] < 32_767 and played(-20_000) == -tops[3]
    s.play(np.full(50 * n, 10_000, np.int16))
    assert (np.frombuffer(s.next(), np.int16) == 3000).all()  # a tune never covers a "stop"
    s.percent = 25
    assert (np.frombuffer(s.next(), np.int16) == 1500).all()
    s.end_tune()
    s.next()
    s.say(hiss(), percent=NORMAL)  # as he learns what the room does to a sound
    assert bytes(s.queue) == hiss().tobytes()


def test_the_voice_check_hears():
    """tools/voice_check.py runs the real Audio with a stop watch as its loudspeaker."""
    code = "import voice_check; a = voice_check.Brain().audio; a.on_chunk(bytes(640)); print(a.mic_q.qsize())"
    tools = Path(__file__).parents[1] / "tools"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=tools, text=True).strip() == "1"


def test_the_same_complaint_a_thousand_times_is_logged_once(caplog):
    async def complains():
        for n in range(1000):
            yield f"overrun!!! (at least {n}.5 ms long)\n".encode()
        yield b"read error: No such device\n"
    asyncio.run(drain(complains(), "arecord"))
    assert [r.getMessage() for r in caplog.records] == [
        "arecord: overrun!!! (at least 0.5 ms long)", "arecord: read error: No such device"]


def test_numbers_from_his_log_without_a_word_of_it(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    from voice_numbers import numbers

    at = "2026-12-20 10:00:{},000 INFO tonypi.voice: {}"
    log = [at.format(second, text) for second, text in (
        ("01", "waking the voice (someone started talking)"),
        ("05", "companion: heard {'text': 'Teddy, sing for the moon.', 'addressed': 'yes', 'p': 0.99, 'db': 31}"),
        ("06", "he answers 0.71 s after the last word"),
        ("07", 'think({"task": "What is a lamp (of): {\'ok\': True} in 0.02 s'),
        ("12", "companion: heard {'text': 'the moon is a lamp', 'addressed': 'no', 'p': 0.2, 'source': 'mic', 'db': None}"),
        ("13", "he stays silent"),
        ("20", "somebody talked over him: 'a lamp that nobody'"),
        ("28", "nothing more after 'It fell off the moon.': quiet for the agent"),
        ("29", "he answers 1.12 s after the last word"),
        ("30", "somebody talked over him: 'Which lamp do you mean?'"),
        ("31", "companion: stop {'why': \"heard 'stop' while moving\", 'latch': True}"),
        ("32", "companion: stop {'why': 'startled by a sudden loud sound (52 dB)', 'latch': False}"),
        ("33", 'act({"move": "bow"}): {\'ok\': False, \'why\': \'too hot\'} in 0.02 s'),
        ("40", "for him: 12 of 100 so far, known after 0.93 s"),
        ("41", "for him: 9 of 100, known after 0.68 s"),
        ("42", "that was for somebody else, and he falls silent"),
        ("43", "that was for somebody else"),
        ("44", "he waited 0.41 s to know that he was meant"),
        ("45", "it was for him after all"),
        ("46", "nobody tells whom people talk to any more: TimeoutError"))] + ["Traceback: moon"]
    t = time.mktime((2026, 12, 20, 10, 0, 10, 0, 0, -1))
    got = "\n".join(numbers(log, [(t, "The moon is a lamp that nobody has to dust.")]))
    assert not any(word in got for word in ("moon", "lamp", "hot", "sing"))
    for line in ("conversations: 1, broken off 0", "for him, 0 perhaps, 1 not", "with three words or more, his own: 1",
                 "talked over him: 2, his own words: 1", "silent: 1",
                 "first sound: 2: median 0.9, the highest tenth from 1.1, highest 1.1; did not wait for more 1 times, cut in "
                 "perhaps 1 times",
                 "for him, dB over the quiet: 1: median 31", "by words: 1, by hands: 0, by a loud sound: 1 [52] dB",
                 "tools: think 1, act 1 (1 refused)", "sentence was for: 1: median 0.7", "not in time 0, nobody could tell 1",
                 "somebody else: 2, he fell silent in the middle: 1, for him after all: 1", "was meant: 1: median 0.4"):
        assert line in got, got
