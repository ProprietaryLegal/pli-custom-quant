# SPDX-License-Identifier: Apache-2.0
"""Forms with a scale for each small block: NVFP4 (blocks of 16, a scale in E4M3 and one FP32 scale a matrix) and MXFP4 (blocks of 32, a power of two). FP8 and INT8 beside them.

A matrix is [rows, columns]. Its blocks lie along the columns, as checkpoints and kernels have them. Both four-bit forms share one code, E2M1: a sign and the sizes in LEVELS.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BETWEEN = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # where one level ends and the next begins
AT_ONCE = 1 << 22  # weights worked on together, so that a large matrix needs little of a card


@dataclass(frozen=True)
class Form:
    """`scales`: every scale a block may have, rising; the byte of the first is `first`. Those from `below` under to `above` over the plain one can win a search."""

    name: str
    group: int
    scales: tuple[float, ...]
    first: int
    below: int
    above: int

    def table(self, device: torch.device) -> Tensor:
        return torch.tensor(self.scales, device=device)

    def matrix_scale(self, weight: Tensor) -> float:
        """NVFP4, the makers' rule: the matrix's largest weight gets level 6 with the largest scale. MXFP4 has none."""
        return float(weight.abs().max().clamp(min=1e-12)) / (6 * 448) if self is NVFP4 else 1.0

    def plain(self, largest: Tensor, scale: float) -> Tensor:
        """Which scale the plain rule gives a block whose largest weight is `largest`. NVFP4: the one nearest to a sixth of it. MXFP4 (OCP): its power of two over 4."""
        table = self.table(largest.device)
        value = (largest.float() / scale).contiguous()
        if self is not NVFP4:
            return (torch.searchsorted(table, value / 4, right=True) - 1).clamp(0, len(table) - 1)
        value = value / 6
        above = torch.searchsorted(table, value).clamp(1, len(table) - 1)
        low, high = table[above - 1], table[above]
        up = (value - low > high - value) | ((value - low == high - value) & ((above - 1 + self.first) % 2 == 1))
        return above - 1 + up.long()

    def size(self, rows: int, columns: int) -> int:
        """Bytes in a file, scales included."""
        return rows * columns // 2 + rows * columns // self.group + (4 if self is NVFP4 else 0)


NVFP4 = Form("nvfp4", 16, tuple((1 + m / 8) * 2.0 ** (e - 7) for e in range(1, 16) for m in range(8) if (e, m) != (15, 7)), 0x08, 10, 9)
MXFP4 = Form("mxfp4", 32, tuple(2.0 ** (byte - 127) for byte in range(1, 251)), 1, 2, 2)
FORMS = {form.name: form for form in (NVFP4, MXFP4)}


class Rounded(Protocol):
    def rows(self, start: int, stop: int) -> Rounded: ...
    def dense(self) -> Tensor: ...
    def published(self, name: str) -> dict[str, Tensor]: ...


@dataclass(frozen=True)
class Blocks:
    """A matrix in four bits. `codes`: one a byte, 0 to 15, bit 3 is the sign. `scales`: the bytes of the blocks' scales."""

    form: Form
    codes: Tensor  # uint8 [rows, columns]
    scales: Tensor  # uint8 [rows, columns / group]
    matrix_scale: float

    def dense(self) -> Tensor:
        """The values in FP32, by slices, so that the largest matrix needs little beside itself."""
        out = torch.empty(self.codes.shape, device=self.codes.device)
        some = slices(self.codes.shape[1])
        table = self.form.table(out.device)
        for to, codes, scales in zip(out.split(some), self.codes.split(some), self.scales.split(some)):
            groups = code_value(codes).view(len(codes), -1, self.form.group)
            size = torch.where(scales == 0, 0.0, table[(scales.long() - self.form.first).clamp(min=0)])  # a makers' file may give an empty block the scale 0
            to.copy_((groups * size[..., None]).view_as(to)).mul_(self.matrix_scale)
        return out

    def rows(self, start: int, stop: int) -> Blocks:
        return Blocks(self.form, self.codes[start:stop], self.scales[start:stop], self.matrix_scale)

    def published(self, name: str) -> dict[str, Tensor]:
        """NVFP4 as NVIDIA's Model Optimizer writes it, MXFP4 as DeepSeek does: two codes a byte, the even column in the low half."""
        packed = {f"{name}.weight": (self.codes[:, 0::2] | self.codes[:, 1::2] << 4).cpu()}
        if self.form is MXFP4:
            return packed | {f"{name}.scale": self.scales.cpu()}
        return packed | {f"{name}.weight_scale": self.scales.view(torch.float8_e4m3fn).cpu(), f"{name}.weight_scale_2": torch.tensor(self.matrix_scale, dtype=torch.float)}


@dataclass(frozen=True)
class Eight:
    """FP8: every weight in E4M3, one FP32 scale a matrix."""

    values: Tensor  # float8_e4m3fn [rows, columns]
    matrix_scale: float

    def dense(self) -> Tensor:
        return self.values.float() * self.matrix_scale

    def rows(self, start: int, stop: int) -> Eight:
        return Eight(self.values[start:stop], self.matrix_scale)

    def published(self, name: str) -> dict[str, Tensor]:
        return {f"{name}.weight": self.values.cpu(), f"{name}.weight_scale": torch.tensor(self.matrix_scale, dtype=torch.float)}


def eight(weight: Tensor, scale: float | None = None) -> Eight:
    scale = float(weight.abs().max().clamp(min=1e-12)) / 448 if scale is None else scale
    return Eight(torch.cat([(some.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn) for some in weight.split(slices(weight.shape[1]))]), scale)


@dataclass(frozen=True)
class Int8:
    """INT8: whole numbers from -127 to 127, one scale a row, in BF16 as engines hold it. For cards that have no FP8 of their own."""

    values: Tensor  # int8 [rows, columns]
    scales: Tensor  # bfloat16 [rows, 1]

    def dense(self) -> Tensor:
        return self.values.float() * self.scales.float()

    def rows(self, start: int, stop: int) -> Int8:
        return Int8(self.values[start:stop], self.scales[start:stop])

    def published(self, name: str) -> dict[str, Tensor]:
        return {f"{name}.weight": self.values.cpu(), f"{name}.weight_scale": self.scales.cpu()}


def int8(weight: Tensor, heavy: Tensor | None = None, plain: bool = False) -> Int8:
    """Each row gets the scale that leaves the smallest error, weighed by `heavy` (one number a column), of 16 from 0.7 of the plain one up to it. Plain: the largest weight is 127."""
    weigh = torch.ones(weight.shape[1], device=weight.device) if heavy is None else heavy.float()
    values, scales = [], []
    for some in weight.split(slices(weight.shape[1])):
        some = some.float()
        top = some.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
        best, chosen = torch.full_like(top, torch.inf), top.bfloat16()
        for share in (1.0,) if plain else torch.linspace(0.7, 1, 16).tolist():
            scale = (top * share).bfloat16()
            error = ((some / scale.float()).round().clamp(-127, 127) * scale.float() - some).square() @ weigh[:, None]
            chosen, best = torch.where(error < best, scale, chosen), torch.minimum(error, best)
        values.append((some / chosen.float()).round().clamp(-127, 127).to(torch.int8))
        scales.append(chosen)
    return Int8(torch.cat(values), torch.cat(scales))


EIGHTS = {"fp8": lambda rows, columns: rows * columns + 4, "int8": lambda rows, columns: rows * columns + 2 * rows}


def size_of(form: str, rows: int, columns: int) -> int:
    """Bytes of a matrix in a file, scales included."""
    return FORMS[form].size(rows, columns) if form in FORMS else EIGHTS[form](rows, columns)


def slices(columns: int) -> int:
    """How many rows of a matrix are worked on together."""
    return max(1, AT_ONCE // columns)


def code_value(codes: Tensor) -> Tensor:
    return torch.tensor(LEVELS + tuple(-x for x in LEVELS), device=codes.device)[codes.int()]


def nearest_code(units: Tensor) -> Tensor:
    """The code nearest to a weight that has been divided by its scale. Ties go to the even code, as in the makers' tools."""
    size = units.abs()
    between = torch.tensor(BETWEEN, device=units.device, dtype=units.dtype)
    code = torch.bucketize(size, between, out_int32=True)  # a value on a border goes to the lower level
    code = code + ((code < 7) & (size == between[code.clamp(max=6).int()]) & (code % 2 == 1))
    return (code + 8 * ((units < 0) & (code > 0))).to(torch.uint8)


def codes_of(packed: Tensor) -> Tensor:
    return torch.stack((packed & 15, packed >> 4), -1).reshape(packed.shape[0], -1)


def searched(weight: Tensor, heavy: Tensor | None = None, scale: float | None = None, form: Form = NVFP4, plain: bool = False) -> Blocks:
    """Each block gets the scale that leaves the smallest error, weighed by `heavy` (one number a column). With `plain` the makers' rule alone."""
    scale = form.matrix_scale(weight) if scale is None else scale
    table = form.table(weight.device)
    weigh = torch.ones(weight.shape[1], device=weight.device) if heavy is None else heavy.float()
    codes, scales = [], []
    for some in weight.split(slices(weight.shape[1])):
        groups = some.float().reshape(len(some), -1, form.group)
        top = form.plain(groups.abs().amax(-1), scale)
        best, chosen = torch.full(top.shape, torch.inf, device=weight.device), top
        for step in () if plain else range(-form.below, form.above + 1):
            at = (top + step).clamp(0, len(table) - 1)
            unit = (table[at] * scale)[..., None]
            error = ((code_value(nearest_code(groups / unit)) * unit - groups).square() * weigh.view(-1, form.group)).sum(-1)
            chosen, best = torch.where(error < best, at, chosen), torch.minimum(error, best)
        codes.append(nearest_code(groups / (table[chosen] * scale)[..., None]).view_as(some))
        scales.append((chosen + form.first).to(torch.uint8))
    return Blocks(form, torch.cat(codes), torch.cat(scales), scale)


def spoiled(good: Blocks) -> Blocks:
    """Every hundredth code one level too large. A judge must see it."""
    codes = good.codes.clone()
    some = codes.view(-1)[::100]
    some += (some & 7 != 7).to(torch.uint8)
    return Blocks(good.form, codes, good.scales, good.matrix_scale)
