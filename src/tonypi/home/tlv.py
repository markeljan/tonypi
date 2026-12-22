"""TLV8, HomeKit's binary format: type byte, length byte, value; a value over 255 bytes continues in the next item."""

from __future__ import annotations

import struct


def encode(*pairs) -> bytes:
    """encode(type, value, type, value, ...); an int value is one byte, a str is UTF-8."""
    out = bytearray()
    for kind, value in zip(pairs[::2], pairs[1::2], strict=True):
        if isinstance(value, int):
            value = bytes([value])
        elif isinstance(value, str):
            value = value.encode()
        if not value:
            out += bytes([kind, 0])
        for i in range(0, len(value), 255):
            part = value[i:i + 255]
            out += bytes([kind, len(part)]) + part
    return bytes(out)


def decode_list(data: bytes) -> list[tuple[int, bytes]]:
    """Every item in order. Repeated types stay separate; only a full 255-byte item is joined with its continuation."""
    out: list[tuple[int, bytes]] = []
    i, joining = 0, False
    while i + 2 <= len(data):
        kind, size = data[i], data[i + 1]
        value = data[i + 2:i + 2 + size]
        if len(value) < size:
            raise ValueError("TLV8 item is cut off")
        if joining and out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + value)
        else:
            out.append((kind, value))
        joining = size == 255
        i += 2 + size
    return out


def decode(data: bytes) -> dict[int, bytes]:
    """The items by type (the first of each)."""
    out: dict[int, bytes] = {}
    for kind, value in decode_list(data):
        out.setdefault(kind, value)
    return out


def u16(v: int) -> bytes:
    return struct.pack("<H", v)


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def f32(v: float) -> bytes:
    return struct.pack("<f", v)
