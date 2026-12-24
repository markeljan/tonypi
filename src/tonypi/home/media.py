"""Pictures and sound from a stream's encoded packets, decoded in this process (PyAV) and only when asked for."""

from __future__ import annotations

import io
import wave
from collections.abc import Sequence
from fractions import Fraction

import av
import numpy as np

CLOCK = Fraction(1, 90_000)
# HomeKit cameras send AAC-ELD without saying so in the packets. This is its decoder setup: ELD, mono, 512 samples a
# frame. FFmpeg's decoder has no 16 kHz tables for it, but 16 and 24 kHz share theirs, so both are opened as 24 kHz
# and the samples keep the stream's real rate (78 dB from Fraunhofer's own decoder, 2026-12-22).
AAC_ELD_MONO = bytes.fromhex("f8ec2000")
Box = tuple[int, int, int, int]  # left, top, right, bottom
WHOLE = (0, 0, 1000, 1000)
SOUND_HOLE_S = 0.1  # sound that comes this much later than expected is no jitter: some of it never arrived


class VideoDecoder:
    """H.264 pictures in, frames out, with no added delay."""

    def __init__(self) -> None:
        self._codec = av.CodecContext.create("h264", "r")
        self._codec.thread_count = 1
        self._codec.flags |= av.codec.context.Flags.low_delay

    def decode(self, data: bytes, pts: int = 0) -> list[av.VideoFrame]:
        packet = av.Packet(data)
        packet.pts = packet.dts = pts
        packet.time_base = CLOCK
        try:
            return list(self._codec.decode(packet))
        except av.error.FFmpegError:
            return []  # a damaged picture; the next keyframe repairs the stream


def luma(frame: av.VideoFrame, step: int = 1) -> np.ndarray:
    """The brightness plane, every step-th pixel, without converting the picture."""
    plane = frame.planes[0]
    return np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:frame.height:step, :frame.width:step]


def bgr(frame: av.VideoFrame, width: int | None = None) -> np.ndarray:
    width = min(width or frame.width, frame.width)
    height = round(frame.height * width / frame.width / 2) * 2
    return frame.to_ndarray(format="bgr24", width=width, height=height)


def jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    import cv2

    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def sheet(frames: list[tuple[str, np.ndarray]], tile_width: int = 480, columns: int = 3) -> np.ndarray:
    """One picture with all frames in reading order, each with its label."""
    import cv2

    tiles = []
    for label, image in frames:
        h = round(image.shape[0] * tile_width / image.shape[1])
        tile = cv2.resize(image, (tile_width, h), interpolation=cv2.INTER_AREA)
        for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(tile, label, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
        tiles.append(tile)
    columns = min(columns, len(tiles))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])


def where_it_moves(images: list[np.ndarray], him: Box | None = None) -> Box:
    """The part of the picture where something moves over these images, the whole picture when nothing does. him = where
    Tony was seen last: then it is all of him with the movement that hangs together with him, whoever else moves."""
    import cv2

    h, w = images[0].shape[:2]
    k = max(1, w // 240)
    small = [cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)[::k, ::k], (5, 5), 0).astype(np.int16)
             for i in images]
    changed = np.max([np.abs(a - b) for a, b in zip(small[1:], small, strict=False)] or [np.zeros_like(small[0])],
                     axis=0) > 14
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if him:
        x0, y0, x1, y1 = (v // k for v in him)
        reach = (x1 - x0) // 2  # an arm to the side, the next step
        _, part = cv2.connectedComponents(cv2.dilate(changed, np.ones((5, 5), np.uint8)))
        his = np.isin(part, part[max(0, y0 - reach):y1 + reach, max(0, x0 - reach):x1 + reach]) & (changed > 0)
        changed = his if his.sum() >= 12 else changed
    ys, xs = np.nonzero(changed)
    if len(xs) < 12:
        return him or (0, 0, w, h)
    (x0, x1), (y0, y1) = np.percentile(xs, (1, 99)) * k, np.percentile(ys, (1, 99)) * k
    if him:
        x0, y0, x1, y1 = min(x0, him[0]), min(y0, him[1]), max(x1, him[2]), max(y1, him[3])
    return round(x0), round(y0), round(x1), round(y1)


def framed(box: Box, image: np.ndarray, margin: float, least: float) -> Box:
    """The box with a margin around it, at least this share of the image wide and high."""
    (h, w), (x0, y0, x1, y1) = image.shape[:2], box
    wide, high = (x1 - x0) / w * (1 + 2 * margin), (y1 - y0) / h * (1 + 2 * margin)
    wide, high = (w * min(1.0, max(least, wide)), h * min(1.0, max(least, high)))
    left, top = min(max(0.0, (x0 + x1 - wide) / 2), w - wide), min(max(0.0, (y0 + y1 - high) / 2), h - high)
    return round(left), round(top), round(left + wide), round(top + high)


# a part of a picture is given in thousandths of it, so that it holds for any size: left, top, right, bottom

def cut(image: np.ndarray, part: Sequence[int]) -> np.ndarray:
    x0, y0, x1, y1 = pixels(part, image)
    return image[y0:y1, x0:x1]


def pixels(part: Sequence[int], image: np.ndarray) -> Box:
    return tuple(v * side // 1000 for v, side in zip(part, image.shape[1::-1] * 2, strict=True))


def within(part: Sequence[int], other: Sequence[int]) -> list[int]:
    """What both have in common."""
    return [f(a, b) for f, a, b in zip((max, max, min, min), part, other, strict=True)]


def back(part: Sequence[int], view: Sequence[int]) -> list[int]:
    """A part of what was cut out of a picture (view), as a part of the whole picture. [] when it is none."""
    if len(part) != 4:
        return []
    left, top, right, bottom = view
    return [round(a + v * (b - a) / 1000) for v, (a, b) in zip(part, ((left, right), (top, bottom)) * 2, strict=True)]


def reach(him: Sequence[int], image: np.ndarray, up: float = 1.5) -> list[int]:
    """The part of the picture where he can be after one move: his size and a half to both sides, `up` times his size above
    his feet, and the floor up to the camera. The faces of people are above that."""
    (h, w), (x0, y0, x1, y1) = image.shape[:2], him
    size = max((x1 - x0) * w, (y1 - y0) * h)
    return within((round(x0 - 1.5 * size / w), round(y1 - up * size / h), round(x1 + 1.5 * size / w), 1000), WHOLE)


def height_of(images: list[np.ndarray]) -> int:
    """Which of these images is the height of a move: the one that differs most from the first."""
    first = images[0][::4, ::4].astype(np.int16)
    return max(range(len(images)), key=lambda i: float(np.abs(images[i][::4, ::4] - first).mean()))


def pcm(frames: list[tuple[float, bytes]], codec: str, rate: int, t0: float | None = None) -> tuple[np.ndarray, int]:
    """Sound frames [(time, data)] to 16-bit mono samples from t0 (or the first frame) on, and their rate. Where some
    never arrived there is silence, so that the rest keeps its time."""
    if codec == "aac-eld":
        decoder = av.CodecContext.create("aac", "r")
        decoder.extradata, decoder.sample_rate, decoder.layout = AAC_ELD_MONO, 24_000, "mono"
    else:
        decoder, rate = av.CodecContext.create("opus", "r"), 48_000
    to_mono, out, n = av.AudioResampler(format="s16", layout="mono"), [], 0
    t0 = frames[0][0] if frames and t0 is None else t0
    for t, data in frames:
        parts = []
        if (missing := round((t - t0) * rate) - n) > SOUND_HOLE_S * rate:
            parts.append(np.zeros(missing, np.int16))
        try:
            for f in decoder.decode(av.Packet(data)):
                f.pts = None
                parts += [r.to_ndarray()[0] for r in to_mono.resample(f)]
        except av.error.FFmpegError:
            pass  # a damaged frame: 20 ms
        n += sum(map(len, parts))
        out += parts
    return (np.concatenate(out) if out else np.zeros(0, np.int16)), rate


def loudness(samples: np.ndarray) -> float:
    """Average level in dB below full scale (-60 and lower is silence, speech nearby about -30)."""
    power = float(np.mean((samples / 32768.0) ** 2)) if len(samples) else 0.0
    return 10 * float(np.log10(max(power, 1e-12)))


def wav(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def mp4(pictures: list[tuple[int, bool, bytes]], size: tuple[int, int], sound: tuple[np.ndarray, int] | None = None,
        sound_offset_s: float = 0.0) -> bytes:
    """An MP4 of encoded pictures [(90 kHz time, keyframe, Annex B)], starting at a keyframe. The video is copied, not
    encoded again, so this costs almost nothing; the sound becomes ordinary AAC."""
    buf = io.BytesIO()
    first = pictures[0][0]
    fps = Fraction(max(1, round((len(pictures) - 1) * 90_000 / max(1, pictures[-1][0] - first))) if len(pictures) > 1
                   else 15)
    with av.open(buf, "w", format="mp4") as out:
        video = out.add_mux_stream("h264", rate=fps, width=size[0], height=size[1], time_base=CLOCK)
        packets = []
        for ts, key, data in pictures:
            p = av.Packet(data)
            p.pts = p.dts = ts - first
            p.time_base, p.is_keyframe, p.stream = CLOCK, key, video
            packets.append(((ts - first) / 90_000, p))
        if sound is not None and len(sound[0]):
            samples, rate = sound
            audio = out.add_stream("aac", rate=rate, layout="mono")
            skip = round(-sound_offset_s * rate)
            samples, start = (samples[skip:], 0) if skip > 0 else (samples, -skip)
            for i in range(0, len(samples), 1024):
                f = av.AudioFrame.from_ndarray(samples[None, i:i + 1024].astype(np.int16), format="s16", layout="mono")
                f.sample_rate, f.pts, f.time_base = rate, start + i, Fraction(1, rate)
                packets += [(float(q.pts * q.time_base), q) for q in audio.encode(f)]
            packets += [(float(q.pts * q.time_base), q) for q in audio.encode(None)]
        for _, p in sorted(packets, key=lambda x: x[0]):
            out.mux(p)
    return buf.getvalue()


def cut_out(clip: bytes, part: Sequence[int], high: int = 720) -> bytes:
    """Only this part of an MP4 (left, top, right, bottom in thousandths of its picture), without its sound."""
    import cv2

    buf = io.BytesIO()
    with av.open(io.BytesIO(clip)) as whole, av.open(buf, "w", format="mp4") as out:
        source = whole.streams.video[0]
        x0, y0, x1, y1 = (v * side // 1000 for v, side in zip(part, (source.width, source.height) * 2, strict=True))
        scale = min(1.0, high / (y1 - y0))
        size = tuple(max(2, round(side * scale / 2) * 2) for side in (x1 - x0, y1 - y0))
        video = out.add_stream("libx264", rate=round(float(source.average_rate or 15)), width=size[0], height=size[1],
                               pix_fmt="yuv420p", options={"preset": "veryfast", "crf": "23"})
        video.codec_context.time_base = CLOCK  # its pictures come at uneven times
        for f in whole.decode(source):
            image = cv2.resize(f.to_ndarray(format="bgr24")[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
            cut = av.VideoFrame.from_ndarray(image, "bgr24")
            cut.pts, cut.time_base = f.pts, f.time_base
            out.mux(video.encode(cut))
        out.mux(video.encode())
    return buf.getvalue()
