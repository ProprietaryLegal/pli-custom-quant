"""Groupwise reference codec. Adapted from PLI Labs' dense 8/9-bit rounding and expert fitting."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]
GROUP = 32
STEPS = np.array([(1 + m / 32) * 2.0 ** (b - 7) for b in range(8) for m in range(32)], np.float32)


class Rounding(str, Enum):
    LEARNED = "learned"
    NEAREST = "nearest"


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def size(shape: tuple[int, int], bits: int) -> int:
    rows, cols = shape
    require(2 <= bits <= 9 and min(shape) > 0, "unsupported width or shape")
    return rows * (4 + (cols + GROUP - 1) // GROUP) + (rows * cols * bits + 7) // 8


def encode(w: Array, gram: Array, bits: int, damping: float,
           rounding: Rounding = Rounding.LEARNED) -> bytes:
    """GPTQ error feedback in descending order of group energy, restoring input order on disk."""
    rows, cols = w.shape
    size((rows, cols), bits)
    require(gram.shape == (cols, cols) and damping > 0 and np.isfinite(gram).all()
            and np.isfinite(w).all(), "bad Gram matrix, damping or weights")
    peak = (1 << (bits - 1)) - 1
    need = np.maximum(np.abs(w).max(axis=1), 1e-30) / (peak + .499) / STEPS[-1]
    powers = np.exp2(np.ceil(np.log2(need))).astype('<f4')
    require(np.all(np.isfinite(powers)) and np.all(powers > 0), "scale out of range")
    strength = np.add.reduceat(gram.diagonal(), np.arange(0, cols, GROUP))
    groups = np.argsort(-strength, kind="stable")
    order = np.concatenate([np.arange(g*GROUP, min(cols, (g+1)*GROUP)) for g in groups])
    upper = None
    if rounding is Rounding.LEARNED:
        h = gram[order][:, order].astype(np.float64)
        h.flat[::cols+1] += damping * h.diagonal().mean()
        upper = np.linalg.cholesky(np.linalg.inv(h)).T.astype(np.float32)
    elif rounding is not Rounding.NEAREST:
        raise ValueError("unknown rounding method")
    values = w[:, order] / powers[:, None]
    codes = np.empty_like(w, dtype=np.int16)
    factors = np.empty((rows, len(groups)), np.uint8)
    j = 0
    for g in groups:
        end = j + min(GROUP, cols - g*GROUP)
        at = np.searchsorted(STEPS, np.abs(values[:, j:end]).max(axis=1)/(peak+.499)).clip(max=255)
        factors[:, g] = at
        factor = STEPS[at]
        while j < end:
            v = values[:, j]
            q = np.rint(v/factor).clip(-peak, peak)
            codes[:, order[j]] = q.astype(np.int16)
            if upper is not None:
                decoded = (q * factor).astype(np.float16).astype(np.float32)
                err = (v - decoded) / upper[j, j]
                values[:, j+1:] -= err[:, None] * upper[j, j+1:]
            j += 1
    # Little-endian offset binary. All ones is reserved to catch a malformed code.
    planes = ((codes.reshape(-1, 1) + peak) >> np.arange(bits, dtype=np.int16)) & 1
    return b"".join((powers.tobytes(), factors.tobytes(), np.packbits(planes, bitorder="little").tobytes()))


def decode(raw: bytes, shape: tuple[int, int], bits: int) -> Array:
    """Independent byte-window reader, including fields that cross a byte boundary."""
    require(len(raw) == size(shape, bits), "wrong record size")
    rows, cols = shape
    count = rows*((cols+GROUP-1)//GROUP)
    powers = np.frombuffer(raw, '<f4', rows)
    factors = np.frombuffer(raw, np.uint8, count, 4*rows).reshape(rows, -1)
    stream = np.frombuffer(raw[4*rows+count:] + b'\0', np.uint8).astype(np.int32)
    byte, shift = np.divmod(np.arange(rows*cols)*bits, 8)
    field = ((stream[byte] | (stream[byte+1] << 8)) >> shift) & ((1 << bits) - 1)
    require(np.all(field != (1 << bits)-1) and np.all(np.isfinite(powers)) and np.all(powers > 0),
            "invalid code or scale")
    q = field.reshape(shape).astype(np.float32) - ((1 << (bits-1))-1)
    y = (q * np.repeat(STEPS[factors], GROUP, axis=1)[:, :cols]).astype(np.float16)
    result: Array = y.astype(np.float32) * powers[:, None]
    require(np.isfinite(result).all(), "non-finite decoded weight")
    return result


@dataclass(frozen=True)
class Unit:
    """[out, in] matrices. A single linear projection or gate, up and down in that order."""
    matrices: tuple[Array, ...]
    limit: float = np.inf

    def __post_init__(self) -> None:
        require(len(self.matrices) in (1, 3) and self.limit > 0, "invalid unit")
        for m in self.matrices:
            require(m.ndim == 2 and m.dtype == np.float32 and np.isfinite(m).all(), "bad matrix")
        if len(self.matrices) == 3:
            a, b, c = self.matrices
            require(a.shape == b.shape == c.T.shape, "expert dimensions disagree")

    def hidden(self, x: Array) -> Array:
        gate, up, _ = self.matrices
        a = np.minimum(x @ gate.T, np.float32(self.limit))
        b = np.clip(x @ up.T, -np.float32(self.limit), np.float32(self.limit))
        return np.asarray(a * np.exp(-np.logaddexp(0, -a)) * b, np.float32)

    def forward(self, x: Array) -> Array:
        z = self.hidden(x) if len(self.matrices) == 3 else x
        return np.asarray(z @ self.matrices[-1].T, np.float32)

    def fit(self, x: Array, weights: Array, bits: int, damping: float, rounding: Rounding) -> bytes:
        require(len(weights) == len(x) and np.all(weights >= 0) and weights.sum() > 0, "bad fit weights")
        gram = np.asarray((x * weights[:, None]).T @ x, np.float32)
        if len(self.matrices) == 1:
            return encode(self.matrices[0], gram, bits, damping, rounding)
        a, b, c = self.matrices
        hidden = self.hidden(x)
        return (encode(a, gram, bits, damping, rounding) + encode(b, gram, bits, damping, rounding)
                + encode(c, np.asarray((hidden * weights[:, None]).T @ hidden, np.float32), bits, damping, rounding))

    def read(self, raw: bytes, bits: int) -> Unit:
        start, decoded = 0, []
        for m in self.matrices:
            shape = (m.shape[0], m.shape[1])
            end = start + size(shape, bits)
            decoded.append(decode(raw[start:end], shape, bits))
            start = end
        require(start == len(raw), "trailing bytes in unit")
        return Unit(tuple(decoded), self.limit)


def self_test() -> None:
    # 1 x 3, power 1, factor index 224 = 1. Codes 0,1,2 at two bits give 0b100100.
    sample = bytes.fromhex("0000803f e0 24")
    assert size((1, 3), 2) == 6
    np.testing.assert_array_equal(decode(sample, (1, 3), 2), [[-1, 0, 1]])
    # Just below the clipping boundary, only the last factor fits.
    for b in range(2, 10):
        peak = 2**(b-1)-1
        w = np.array([[-(peak+.49)*1.96875, 0, (peak+.49)*1.96875]], np.float32)
        data = encode(w, np.eye(3, dtype=np.float32), b, .3)
        assert data[:5] == bytes.fromhex("0000803f ff")
        assert int.from_bytes(data[5:], "little") == (peak << b) + (2*peak << (2*b))
        np.testing.assert_array_equal(decode(data, (1, 3), b), np.array([[-peak*1.96875, 0, peak*1.96875]], np.float16))
    # At eight bits 127 * 1.96875 = 250.03125, but the FP16 reader returns 250.
    # With damped diagonal 1.3 and off-diagonal .65 the next value gains .03125 / 2.
    # That takes .98 above the .984375 rounding threshold only with feedback.
    pair = np.array([[250.03125, .98]], np.float32)
    h = np.array([[1., .65], [.65, 1.]], np.float32)
    plain = encode(pair, h, 8, .3, Rounding.NEAREST)
    learned = encode(pair, h, 8, .3, Rounding.LEARNED)
    np.testing.assert_array_equal(decode(plain, (1, 2), 8), [[250., 0.]])
    np.testing.assert_array_equal(decode(learned, (1, 2), 8), [[250., 1.96875]])
    print("precision OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", required=True)
    p.parse_args()
    self_test()
