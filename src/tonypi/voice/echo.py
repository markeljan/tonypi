"""His own voice taken out of his own microphone, so that he hears who talks while he does.

At the microphone he is 15 to 25 dB louder than somebody a metre away. A canceller made for conferences (WebRTC's, until
2026-12-23) then takes out both of them: of what six test voices said over his story, 4 % of the words were left. With this
one it is 85 to 97 % (a recogniser in a simulated room; docs/COMPANION.md). `Filter` learns what the way from the loudspeaker to
the microphone does to a sound, and subtracts it. It is thorough and slow. When somebody holds him, turns him or puts him
down, the way is another one from word to word, and `Follower` takes out what the first one then leaves: without it he heard
himself in 8 of 10 answers, broke them off and answered himself, with it in 1 of 144. What cannot be learned at all, the
bending of a small loudspeaker above all, still has words in it, so `Gate` holds it back unless there is more than he can
have left behind.

`Filter` learns little from his answers, which are short, so it is given a soft hiss first (`Audio._learn_room`).
"""

from __future__ import annotations

import collections
from collections.abc import Iterable

import numpy as np

PIECE = 320  # samples in 20 ms at 16 kHz
BINS = PIECE + 1  # 25 Hz apart
CLIPPED = 32_700
SILENCE = bytes(6 * PIECE)  # 20 ms at 48 kHz
WINDOW = np.sqrt(np.hanning(2 * PIECE + 1)[:-1]).astype(np.float32)  # 40 ms


def power(spectrum: np.ndarray) -> np.ndarray:
    return spectrum.real ** 2 + spectrum.imag ** 2


def others_since(words: Iterable[bool], quiet: int = 0) -> int:
    """How many pieces ago somebody else began to talk, who still does or did until a moment ago (0: nobody). `words` says
    of each piece, the newest first, whether there was more in it than he leaves behind; for the `quiet` newest he had
    finished. While he talks that happens in 4 pieces a second at the most without anybody there, and after his last word
    hardly ever (160 answers in four simulated rooms); of somebody who begins half a second before he ends it is 10 to 50."""
    since = heard = 0
    for n, there in enumerate(words, 1):
        if there:
            since, heard = n, heard + (3 if n <= quiet else 1)
        elif n - since > (25 if heard else 75):  # half a second between two words, 1.5 s after the last one
            break
    return since + Gate.BACK if heard > 5 else 0


class Filter:
    """The way from the loudspeaker to the microphone, learned while he talks: a partitioned-block frequency-domain Kalman
    filter (Enzner and Vary 2006; Kuech, Mabande and Enzner 2014). While somebody else talks it hardly learns, because it
    weighs every lesson by what it still doubts and by how much there is that is not him."""

    PARTS = 16  # of 20 ms: he is heard about 110 ms after his piece, and then the room sends him back
    DOUBT = np.array([0.1] * 4 + [1.0, 1.0] + [0.6 ** k for k in range(1, PARTS - 5)], np.float32)[:, None]
    KEEPS = 0.99995  # of what it knew, 20 ms later: the way hardly changes
    KNOWS = 75  # lessons (1.5 s of him) until it can tell him from others

    def __init__(self) -> None:
        self.forget()
        self.silence()

    def forget(self) -> None:
        self.way = np.zeros((self.PARTS, BINS), np.complex64)
        self.doubt = np.repeat(self.DOUBT, BINS, axis=1)  # the variance of `way`
        self.others = np.full(BINS, 1e4, np.float32)  # the power of what is not him
        self.lessons, self.before, self.after = 0, 0.0, 0.0

    def silence(self) -> None:
        """The loudspeaker has had nothing to play for a while."""
        self.far = np.zeros(2 * PIECE, np.float32)
        self.played = np.zeros((self.PARTS, BINS), np.complex64)
        self.heard = 0  # pieces that he can still be heard

    def __call__(self, mic: np.ndarray, far: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The next 20 ms: the microphone without him, and him as far as it knows."""
        self.far = np.concatenate((self.far[PIECE:], far))
        self.played = np.concatenate((np.fft.rfft(self.far)[None], self.played[:-1]))
        him = np.fft.irfft((self.way * self.played).sum(0), 2 * PIECE)[PIECE:]
        left, self.heard = mic - him, self.heard - 1
        if far @ far > 100 * PIECE:
            self.heard = self.PARTS
            if np.abs(mic).max() < CLIPPED:
                self._learn(left)
                self.before = 0.98 * self.before + 0.02 * float(mic @ mic)
                self.after = 0.98 * self.after + 0.02 * float(left @ left)
                if self.lessons > 50 and self.after > 1.5 * self.before:  # worse than nothing: the sound card began anew
                    self.forget()
        return left, him.astype(np.float32)

    def _learn(self, left: np.ndarray) -> None:
        self.lessons += 1
        error = np.fft.rfft(np.concatenate((np.zeros_like(left), left)))
        self.others = 0.8 * self.others + 0.2 * power(error)
        gain = self.doubt * self.played.conj() / ((self.doubt * power(self.played)).sum(0) + 4 * self.others + 1e-6)
        step = np.fft.irfft(gain * error)
        step[:, PIECE:] = 0  # each part is 20 ms long
        self.way = self.KEEPS * (self.way + np.fft.rfft(step))
        self.doubt = (self.KEEPS ** 2 * (1 - 0.5 * (gain * self.played).real).clip(0, 1) * self.doubt
                      + (1 - self.KEEPS ** 2) * power(self.way))


class Follower:
    """What has changed about the way since `Filter` learned it: least squares over the last tenth of a second, for each tone
    by itself, from what that one takes for him to what it leaves. While he is moved it takes 13 dB more of him away, and of
    others who talk meanwhile twice as many words arrive."""

    FRAMES, KEEPS = 3, 0.92  # of 40 ms, 10 ms apart; of what it knew, 10 ms later
    LEAST = np.eye(FRAMES, dtype=np.complex64) * 200 * PIECE  # fainter tones of him teach it nothing
    LATE = 3 * PIECE // 2  # samples: it gives everything back 30 ms late
    DONE = np.convolve(WINDOW ** 2, np.tile([0.5] + [0] * (PIECE // 2 - 1), 5))[LATE:PIECE + 2 * LATE].astype(np.float32)

    def __init__(self) -> None:
        self.left = np.zeros(PIECE + self.LATE, np.float32)
        self.silence(self.left[:PIECE])

    def silence(self, mic: np.ndarray) -> None:
        """He is not to be heard: 20 ms that need nothing done to them."""
        self.left = np.concatenate((self.left[PIECE:], mic))
        self.out = self.left * self.DONE  # what the frames until now would have made of it
        self.him = np.zeros_like(self.left)
        self.tones = np.zeros((BINS, self.FRAMES), np.complex64)  # of him, the newest frame first
        self.his = np.zeros((BINS, self.FRAMES, self.FRAMES), np.complex64)  # him with himself, and with what is left
        self.shared = np.zeros((BINS, self.FRAMES), np.complex64)

    def __call__(self, left: np.ndarray, him: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """20 ms of what is left now, of him, and of what was taken away here."""
        self.left, self.him = np.concatenate((self.left[PIECE:], left)), np.concatenate((self.him[PIECE:], him))
        self.out = np.concatenate((self.out[PIECE:], np.zeros(PIECE, np.float32)))
        for frame in (slice(0, 2 * PIECE), slice(PIECE // 2, 5 * PIECE // 2)):
            sound = np.fft.rfft(self.left[frame] * WINDOW)
            self.tones = np.concatenate((np.fft.rfft(self.him[frame] * WINDOW)[:, None], self.tones[:, :-1]), 1)
            self.his = self.KEEPS * self.his + self.tones[:, :, None].conj() * self.tones[:, None]
            self.shared = self.KEEPS * self.shared + self.tones.conj() * sound[:, None]
            way = np.linalg.solve(self.his + self.LEAST, self.shared[..., None])[..., 0]
            self.out[frame] += np.fft.irfft(sound - (way * self.tones).sum(1)) * WINDOW / 2
        out = self.out[:PIECE]
        return out, self.him[:PIECE], self.left[:PIECE] - out


class Gate:
    """Lets through what is left without his voice while nothing of him can be in it, or while somebody else talks."""

    BANDS = np.array([12, 18, 26, 36, 50, 70, 100, 130, 160])  # x 25 Hz: 300 to 4000 Hz, where words are
    OVER_DB = 7.0  # this much more than he leaves behind is somebody else
    TAKEN = 0.125  # of what `Follower` has just had to take away, so much can be left
    HOLD, BACK = 40, 6  # pieces: it stays open for 0.8 s, and what was said in the 0.12 s before is not lost
    DIES = 0.75  # his power, from piece to piece, as in a room that rings for a second: furnished ones do for half of that

    def __init__(self) -> None:
        self.sound = np.zeros(2 * PIECE, np.float32)
        self.him, self.taken = np.zeros((2, 2 * PIECE), np.float32)
        self.rings = np.zeros(len(self.BANDS) - 1)  # his power, dying away as it does in a room
        self.leaves_db = np.zeros(len(self.BANDS) - 1)  # what the filters leave of it ...
        self.strays = np.zeros(len(self.BANDS) - 1)  # ... and more than that while he is moved
        self.room_db, self.n = 0.0, 0  # the quiet, and for how many pieces it has been listened to
        self.over_db = 0.0
        self.open = 0  # pieces that it stays open
        self.waiting: collections.deque[tuple[np.ndarray, bool]] = collections.deque()
        self.words = False  # somebody else is to be heard in the piece that it has just given back

    def __call__(self, left: np.ndarray, him: np.ndarray | None = None, taken: np.ndarray | None = None,
                 lessons: int = 0) -> np.ndarray | None:
        """20 ms, or None for silence. Where it had to open it runs 0.12 s behind, until nobody talks any more."""
        self.sound = np.concatenate((self.sound[PIECE:], left))
        sound = self._bands(self.sound)
        his, band = self._his(sound, him, taken, lessons), float(sound.sum())
        band_db = 10 * np.log10(band)
        if not self.n:
            self.room_db = band_db
        elif his < 0.1 * band:  # it rises slowly while somebody talks, and falls quickly
            self.room_db += max(0.04, 4 / self.n) if band_db > self.room_db else -0.4
        self.n += 1
        room = 10 ** (self.room_db / 10)
        over_db, was_db = float(band_db - 10 * np.log10(his + room)), self.over_db
        self.over_db = over_db
        words = (over_db + was_db) / 2 > self.OVER_DB
        self.open = self.HOLD if words else max(0, self.open - 1)
        nothing_of_him = his < 0.5 * room
        if nothing_of_him and not self.open:
            self.waiting.clear()
        self.waiting.append((left, words))
        if nothing_of_him or self.open:
            left, self.words = self.waiting.popleft()
            return left
        if len(self.waiting) > self.BACK:
            self.waiting.popleft()
        self.words = False
        return None

    def _bands(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(power(np.fft.rfft(x * WINDOW)), self.BANDS)[:-1] + 1.0

    def _his(self, sound: np.ndarray, him: np.ndarray | None, taken: np.ndarray | None, lessons: int) -> float:
        """The power that he can have left behind."""
        self.rings, self.strays = self.DIES * self.rings, self.DIES * self.strays
        if taken is not None:
            self.taken = np.concatenate((self.taken[PIECE:], taken))
            self.strays = np.maximum(self.strays, self.TAKEN * self._bands(self.taken))
        if him is not None:
            self.him = np.concatenate((self.him[PIECE:], him))
            his = self._bands(self.him)
            self.rings = np.maximum(self.rings, his + 0.01 * his.sum())  # he is bent: some of it in every band
            if lessons < 2:
                self.leaves_db[:] = 0
            if his.sum() > 1e6:  # for each band, what is left in 6 of 10 pieces
                step = max(0.07, 2 / (1 + lessons / 20))
                above = (10 * np.log10(sound / self.rings) > self.leaves_db) & (sound > self.strays)
                self.leaves_db = np.maximum(self.leaves_db + step * np.where(above, 0.6, -0.4), -36)
        return float(np.maximum(self.rings * 10 ** (self.leaves_db / 10), self.strays).sum())


class Echo:
    """The microphone without his own voice. It has to know what the loudspeaker plays."""

    LAG = 3  # pieces of 20 ms that wait here, so that neither side has to be punctual
    LOW_PASS = np.sinc(np.arange(-24, 25) / 3) * np.hamming(49) / 3  # from 48 to 16 kHz

    def __init__(self, given: collections.deque[bytes]) -> None:
        self.given = given  # what the loudspeaker was given, 20 ms a piece
        self.filter, self.follower, self.gate = Filter(), Follower(), Gate()
        self._before = np.zeros(48, np.int16)
        self._dry, self._fewest, self._n = True, 99, 0

    def clean(self, chunk: bytes, needed: bool) -> bytes:
        """The next 20 ms. needed: he talks, or did a moment ago."""
        far = np.concatenate((self._before, np.frombuffer(self._beside(), np.int16)))
        self._before = far[-48:]
        mic = np.frombuffer(chunk, np.int16).astype(np.float32)
        if needed:
            far = np.convolve(far, self.LOW_PASS, "valid")[::3].astype(np.float32)
            left, him = self.filter(mic, far)
            guesses = self.filter.lessons < self.filter.KNOWS
            left, him, taken = self.follower(left, np.zeros_like(him) if guesses else him)
            out = self.gate(left, mic if guesses and self.filter.heard > 0 else him, taken, self.filter.lessons)
        else:
            self.filter.silence()
            self.follower.silence(mic)
            out = self.gate(mic)
        return bytes(len(chunk)) if out is None else out.clip(-32768, 32767).astype(np.int16).tobytes()

    def _beside(self) -> bytes:
        """The piece for the loudspeaker that belongs beside this one from the microphone. Both run on the clock of the
        same sound card: this only has to be put right after one of them has stood still."""
        waiting, self._n = len(self.given), self._n + 1
        self._fewest = min(self._fewest, waiting)
        if self._n % 50 == 0:
            for _ in range(self._fewest - self.LAG):
                self.given.popleft()
            waiting, self._fewest = len(self.given), 99
        self._dry = waiting < self.LAG if self._dry else not waiting
        return SILENCE if self._dry else self.given.popleft()
