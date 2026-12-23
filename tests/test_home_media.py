"""The desk camera's parts without a camera: packets to pictures, pictures to files, and how late they are."""
import io
import struct

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("pylibsrtp")
pytest.importorskip("cv2")

from home_fakes import film, fragments  # noqa: E402

from tonypi.home import media, tlv  # noqa: E402
from tonypi.home.rtp import (H264Assembler, Reorder, RtpPacket, SoundAssembler, Srtp, Ticks, Timeline,  # noqa: E402
                             parse_rtp)
from tonypi.home.sync import LagEstimator, fit_lag  # noqa: E402


def packet(seq, payload=b"\x41x", ts=0, marker=True, at=0.0):
    return RtpPacket(seq & 0xFFFF, ts, marker, 7, payload, at)


def test_tlv_joins_long_values_and_keeps_repeated_items_apart():
    long = bytes(range(256)) * 3
    data = tlv.encode(1, long, 2, "tony", 3, 5)
    assert tlv.decode(data) == {1: long, 2: b"tony", 3: b"\5"}
    assert [v for k, v in tlv.decode_list(tlv.encode(3, 1, 0, b"", 3, 2)) if k == 3] == [b"\1", b"\2"]
    with pytest.raises(ValueError):
        tlv.decode_list(b"\1\5ab")


def test_packets_come_out_in_order_across_the_wrap_and_a_missing_one_is_reported():
    order, out = Reorder(hold_s=0.08), []
    for i, seq in enumerate([65534, 0, 65535, 1, 3, 4]):  # 65535 late, 2 lost
        out += order.feed(packet(seq, at=i * 0.001))
    assert [p.seq for p, _ in out] == [65534, 65535, 0, 1]
    out += order.feed(packet(5, at=1.0))
    assert [(p.seq, gap) for p, gap in out[4:]] == [(3, True), (4, False), (5, False)] and order.lost == 1


def test_pictures_are_put_together_and_wait_for_a_keyframe_after_a_loss():
    a, sps, pps, key, delta = H264Assembler(), b"\x67sps", b"\x68pps", b"\x65" + b"k" * 3000, b"\x41delta"
    stap = b"\x18" + b"".join(struct.pack("!H", len(n)) + n for n in (sps, pps))
    parts = [stap, *fragments(key)]
    done = [a.feed(packet(i, p, 1, i == len(parts) - 1), False) for i, p in enumerate(parts)]
    whole = b"".join(b"\0\0\0\1" + n for n in (sps, pps, key))
    assert done[:-1] == [None] * (len(parts) - 1) and done[-1] == (1, True, whole, False)
    assert a.feed(packet(9, delta, 2), False) == (2, False, b"\0\0\0\1" + delta, False)
    assert a.feed(packet(11, delta, 3), True)[3] is True  # after a gap nothing counts ...
    assert a.feed(packet(12, delta, 4), False)[3] is True
    assert a.feed(packet(13, key[:50], 5), False)[3] is False  # ... until the next whole keyframe


def test_a_restarted_sender_loses_nothing_and_time_goes_on():
    from pylibsrtp import Policy, Session

    key = bytes(range(30))

    def sender():
        s = Session(Policy(key=key, ssrc_type=Policy.SSRC_ANY_OUTBOUND))
        return lambda seq: s.protect(struct.pack("!BBHII", 0x80, 99, seq, 0, 7) + b"%d" % seq)

    srtp, first = Srtp([b"0" * 30, key]), sender()
    got = [p for i in range(200) for p in srtp.open(first(i))]
    again = sender()  # the plugin restarted: the same key, counting from 0
    got += [p for i in range(20) for p in srtp.open(again(i))]
    assert [int(parse_rtp(p, 0).payload) for p in got] == [*range(200), *range(20)] and srtp.starts == 2

    ticks = Ticks(90_000)
    assert ticks(0xFFFF_FFF0, 0.0) == 0 and ticks(0x10, 0.01) == 32  # wrapped
    assert ticks(2_000_000_000, 2.01) == 32 + 180_000  # started over somewhere else: our own clock counts
    assert ticks(2_000_450_000, 7.01) == 32 + 630_000 and ticks(2_000_000_000, 8.01) == 32 + 720_000


def test_the_least_delayed_packet_gives_the_time():
    line = Timeline(window_s=30)
    offsets = [line(t / 10, 100 + t / 10 + late) for t, late in enumerate([0.4, 0.2, 0.0, 0.3, 0.4, 0.1])]
    assert offsets[-1] == pytest.approx(100.0)


def test_sound_frames_whole_split_and_opus():
    a = SoundAssembler()
    assert a.feed(b"\x00\x10" + struct.pack("!H", 3 << 3) + b"abc") == ("aac-eld", [b"abc"])
    head = b"\x00\x10" + struct.pack("!H", 6 << 3)
    assert a.feed(head + b"abc") == ("aac-eld", []) and a.feed(head + b"def") == ("aac-eld", [b"abcdef"])
    two = b"\x00\x20" + struct.pack("!HH", 2 << 3, 1 << 3) + b"xyz"
    assert a.feed(two) == ("aac-eld", [b"xy", b"z"])
    assert a.feed(b"\x78opus")[0] == "opus"


def test_a_clip_keeps_pictures_and_sound_together():
    import av

    pictures = [(round(t * 90_000), key, data) for t, key, data in film(3, ())]
    beep = (np.sin(np.arange(16_000 * 3) / 5) * 9000).astype(np.int16)
    data = media.mp4(pictures, (640, 360), (beep, 16_000), sound_offset_s=-0.5)
    with av.open(io.BytesIO(data)) as clip:
        assert len(list(clip.decode(video=0))) == 30
        assert float(clip.streams.audio[0].duration * clip.streams.audio[0].time_base) == pytest.approx(2.5, abs=0.15)
    assert media.loudness(beep) == pytest.approx(-14.2, abs=0.5) and media.loudness(np.zeros(5, np.int16)) < -100
    assert media.wav(beep, 16_000)[:4] == b"RIFF"


def test_sound_that_never_arrived_is_silence_and_the_rest_keeps_its_time():
    from fractions import Fraction

    import av

    codec = av.CodecContext.create("libopus", "w")
    codec.sample_rate, codec.layout, codec.format, codec.time_base = 48_000, "mono", "s16", Fraction(1, 48_000)
    beep = (np.sin(np.arange(960) / 5) * 9000).astype(np.int16)[None]
    packets = []
    for i in range(100):
        f = av.AudioFrame.from_ndarray(beep, format="s16", layout="mono")
        f.sample_rate, f.pts = 48_000, i * 960
        packets += [bytes(p) for p in codec.encode(f)]
    jitter = np.random.default_rng(1).uniform(0, 0.04, len(packets))
    heard = [(10 + i * 0.02 + (2.0 if i >= 50 else 0.0) + jitter[i], p) for i, p in enumerate(packets)]
    samples, rate = media.pcm(heard, "opus", 24_000, t0=9.5)
    loud = [np.abs(samples[round(t * rate):round((t + 0.1) * rate)]).max() > 1000 for t in np.arange(0, 4.4, 0.1)]
    assert rate == 48_000 and len(samples) / rate == pytest.approx(4.5, abs=0.1)
    assert [i / 10 for i in range(1, 44) if loud[i] != loud[i - 1]] == pytest.approx([0.5, 1.5, 3.5], abs=0.11)


def test_a_sheet_zooms_in_on_what_moves():
    decoder = media.VideoDecoder()
    images = [media.bgr(f) for t, _, data in film(3, ((1.0, 2.0),)) for f in decoder.decode(data, round(t * 90_000))]
    arm = media.where_it_moves(images)
    x0, y0, x1, y1 = media.framed(arm, images[0], 0.35)
    assert x0 < 200 and x1 > 320 and y0 < 200 and y1 > 216  # the arm is in it ...
    assert (x1 - x0) * (y1 - y0) < 640 * 360 / 4 and (x1 - x0) / (y1 - y0) == pytest.approx(16 / 9, abs=0.05)
    assert media.where_it_moves(images[:9]) == (0, 0, 640, 360)  # ... and without movement the whole picture is
    assert media.sheet([("a", images[0])] * 5, 160, 3).shape == (180, 480, 3)
    for i, image in enumerate(images):
        image[250:350, 560 + i % 8 * 5:640] = 255  # somebody at the edge of the picture moves too
    assert media.where_it_moves(images)[2] > 550
    him = (arm[0] - 20, arm[1] - 60, arm[2], arm[3] + 90)
    near = media.where_it_moves(images, him)
    assert near[2] < 500 and all(near[i] <= him[i] for i in (0, 1)) and all(near[i] >= him[i] for i in (2, 3))
    assert media.where_it_moves(images[:1], him) == him  # he stands still
    high = media.framed(near, images[0], 0.12, same_shape=False, least=0.1)
    assert (high[2] - high[0]) / (near[2] - near[0]) == pytest.approx(1.24, abs=0.02)  # no wider than it has to be
    assert (high[3] - high[1]) / (near[3] - near[1]) == pytest.approx(1.24, abs=0.02)


def movement(moves, lag, until, rng=np.random.default_rng(3)):
    return [(t, (0.03 if any(a <= t - lag <= b for a, b in moves) else 0.0) + 0.002 * rng.random())
            for t in np.arange(0, until, 1 / 15)]


def test_the_delay_is_measured_from_his_own_moves():
    moves = [(10.0, 12.0), (20.0, 21.0), (30.0, 33.0)]
    for lag in (0.3, 4.7, 11.0):
        assert fit_lag(movement(moves, lag, 50), moves)[0] == pytest.approx(lag, abs=0.1)
    assert fit_lag(movement([], 3, 50), moves) is None  # he moved, the picture did not
    assert fit_lag(movement([(14, 26)], 0, 50), moves) is None  # somebody else moved


def test_the_delay_is_kept_for_the_next_session_as_an_earlier_one():
    e = LagEstimator()
    assert e.lag.source == "assumed"
    assert e.moved(10, 12, movement([(10, 12)], 3.0, 30)).source == "measured"
    e.new_session()
    assert (e.lag.source, round(e.lag.seconds, 1)) == ("earlier", 3.0)
    assert e.moved(40, 42, movement([], 3.0, 60)).source == "earlier"  # no clear match changes nothing
