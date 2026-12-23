"""Read Next Day Wildfire Spread TFRecord files without TensorFlow.

Only what those files use is supported: uncompressed TFRecord framing with its
CRC-32C checksums, holding tf.train.Example messages made of float lists.
Anything damaged or unexpected raises ValueError with a plain message.
"""
from __future__ import annotations

import struct

import numpy as np

from app.vision.r5_unet import LAYERS, TILE

CELLS = TILE * TILE
TARGET = "FireMask"


def _table():
    out = []
    for n in range(256):
        for _ in range(8):
            n = (n >> 1) ^ 0x82F63B78 if n & 1 else n >> 1
        out.append(n)
    return tuple(out)


_CRC = _table()


def masked_crc(data):
    """CRC-32C with the rotation TFRecord applies to it."""
    c = 0xFFFFFFFF
    for b in data:
        c = _CRC[(c ^ b) & 255] ^ (c >> 8)
    c ^= 0xFFFFFFFF
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def records(data):
    """Yield each record's bytes, checking both checksums."""
    pos, n = 0, 0
    while pos < len(data):
        head = data[pos:pos + 12]
        if len(head) < 12:
            raise ValueError(f"record {n} is cut short")
        size, crc = struct.unpack("<QI", head)
        if masked_crc(head[:8]) != crc:
            raise ValueError("this is not a TFRecord file" if n == 0
                             else f"record {n} has a damaged header")
        body = data[pos + 12:pos + 12 + size]
        tail = data[pos + 12 + size:pos + 16 + size]
        if len(body) < size or len(tail) < 4:
            raise ValueError(f"record {n} is cut short")
        if masked_crc(body) != struct.unpack("<I", tail)[0]:
            raise ValueError(f"record {n} is damaged (checksum does not match)")
        yield body
        pos += 16 + size
        n += 1


def _varint(b, i):
    out = shift = 0
    while True:
        if i >= len(b) or shift > 63:
            raise ValueError("record is not a valid tf.train.Example")
        out |= (b[i] & 127) << shift
        i += 1
        if b[i - 1] < 128:
            return out, i
        shift += 7


def _fields(b):
    """Yield (field number, wire type, value) for one protobuf message."""
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        wire = key & 7
        if wire == 0:
            value, i = _varint(b, i)
        elif wire in (1, 2, 5):
            size = 8 if wire == 1 else 4
            if wire == 2:
                size, i = _varint(b, i)
            value, i = b[i:i + size], i + size
            if len(value) < size:
                raise ValueError("record is not a valid tf.train.Example")
        else:
            raise ValueError("record is not a valid tf.train.Example")
        yield key >> 3, wire, value


def _messages(b, number):
    return [v for n, w, v in _fields(b) if n == number and w == 2]


def _floats(feature):
    """Values of a float list, or None when the feature holds another type."""
    lists = _messages(feature, 2)
    if not lists:
        return None
    parts = [v for n, w, v in _fields(lists[0]) if n == 1 and w in (2, 5)]
    raw = b"".join(parts)
    if len(raw) % 4:
        raise ValueError("record is not a valid tf.train.Example")
    return np.frombuffer(raw, "<f4")


def parse_example(body):
    """{feature name: float32 array} for one tf.train.Example."""
    out = {}
    for features in _messages(body, 1):
        for entry in _messages(features, 1):
            name, value = _messages(entry, 1), _messages(entry, 2)
            if name and value:
                values = _floats(value[0])
                if values is not None:
                    out[name[0].decode("utf-8", "replace")] = values
    return out


def read_tiles(data, max_tiles=None):
    """Stack a file's records into {layer: (B, 64, 64)}.

    All 12 input layers must be in every record. FireMask, what really happened
    the next day, is returned only when every record has it.
    """
    rows = []
    for n, body in enumerate(records(data)):
        if max_tiles is not None and n >= max_tiles:
            raise ValueError(f"the file has more than {max_tiles} tiles")
        rec = parse_example(body)
        missing = [k for k in LAYERS if k not in rec]
        if missing:
            raise ValueError(f"record {n} is missing input layers: {', '.join(missing)}")
        for k in LAYERS + ((TARGET,) if TARGET in rec else ()):
            if rec[k].size != CELLS:
                raise ValueError(f"record {n}: layer {k} has {rec[k].size} values, "
                                 f"expected {CELLS} ({TILE} x {TILE})")
        rows.append(rec)
    if not rows:
        raise ValueError("the file is empty")
    names = LAYERS + ((TARGET,) if all(TARGET in r for r in rows) else ())
    return {k: np.stack([r[k].reshape(TILE, TILE) for r in rows]) for k in names}
