# SPDX-License-Identifier: Apache-2.0
"""Rounding a matrix to a four-bit form so that what is left over hurts the model's answers least.

An error E of a matrix costs trace(E' out E in): `in` and `out` are the two squares of prices.py. Blocks are rounded one after another, each to the scale and the codes that
cost least once the errors made before it are known: those of later columns through `in` (GPTQ), those of later rows through `out` (YAQA, arXiv 2505.22988, equation 6). The
scale is searched inside that loop. Blocks that do not feel each other are rounded together: all that lie on one slanting line of the matrix.
"""
from __future__ import annotations

import ctypes
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from fourbit import NVFP4, Blocks, Form, code_value, nearest_code


def halves(square: Tensor, block: int, damp: float, shrink: float = 0.0) -> tuple[Tensor, Tensor]:
    """The square, less `shrink` of all that is beside its diagonal, plus `damp` x its mean diagonal, = L D L'. L [n, n] is lower with unit blocks on its diagonal,
    D [n / block, block, block] is what lies between."""
    n = len(square)
    full = square.to(torch.double, copy=True)
    diagonal = full.diagonal().clone()
    full.mul_(1 - shrink).diagonal().copy_(diagonal + damp * diagonal.mean())
    root = torch.linalg.cholesky(full)
    del full
    at = torch.arange(n // block, device=square.device)
    corner = root.view(n // block, block, n // block, block)[at, :, at]
    back = torch.linalg.solve_triangular(corner, torch.eye(block, device=square.device, dtype=torch.double).expand_as(corner), upper=False)
    lower = torch.einsum("nkb,kbc->nkc", root.view(n, n // block, block), back).reshape(n, n).float()
    return lower, (corner @ corner.mT).float()


@dataclass(frozen=True)
class Inner:
    """The square D of each group of columns as l d l', for rounding its weights one after another."""

    lower: Tensor  # [groups, group, group]
    weight: Tensor  # [groups, group]
    diagonal: Tensor  # [groups, group]

    @classmethod
    def of(cls, between: Tensor) -> Inner:
        root = torch.linalg.cholesky(between.double())
        size = root.diagonal(dim1=1, dim2=2)
        return cls((root / size[:, None]).float().contiguous(), size.square().float().contiguous(), between.diagonal(dim1=1, dim2=2).float().contiguous())


Found = tuple[Tensor, Tensor, Tensor]


def in_torch(target: Tensor, inner: Inner, which: Tensor, scale: float, form: Form, tries: int = 6) -> Found:
    """Rounds blocks [n, group], each with the square of its column group `which` [n]: their codes, their scales as places in the form's table, their values.

    Every scale that can win is tried with each weight rounded for itself; the best `tries` are then tried weight after weight, the later weights' errors known.
    """
    group, table = form.group, form.table(target.device)
    heavy = inner.diagonal[which]
    at = (form.plain(target.abs().amax(-1), scale)[:, None] + torch.arange(-form.below, form.above + 1, device=target.device)).clamp(0, len(table) - 1)
    units = table[at] * scale
    some = target[:, None] / units[..., None]
    cost = ((code_value(nearest_code(some)) - some).square() * heavy[:, None]).sum(-1) * units.square()
    best = cost.topk(min(tries, cost.shape[1]), -1, largest=False).indices
    at, units = at.gather(1, best), units.gather(1, best)
    lower, weight = inner.lower[which], inner.weight[which]
    cost = torch.zeros(at.shape, device=target.device)
    codes = torch.zeros(*at.shape, group, dtype=torch.uint8, device=target.device)
    felt = torch.zeros(*at.shape, group, device=target.device)
    for k in reversed(range(group)):
        want = target[:, k, None] + felt[..., k]
        code = nearest_code(want / units)
        value = code_value(code) * units
        cost += weight[:, k, None] * (want - value).square()
        codes[..., k] = code
        felt[..., :k] += (target[:, k, None] - value)[..., None] * lower[:, None, k, :k]
    win = cost.argmin(-1, keepdim=True)
    codes = codes.gather(1, win[..., None].expand(-1, 1, group))[:, 0]
    return codes, at.gather(1, win)[:, 0], code_value(codes) * units.gather(1, win)


class OnCard:
    """rounding.cu, compiled: what `in_torch` does, at every scale weight after weight, in one launch."""

    def __init__(self, library: Path):
        self.call = ctypes.CDLL(str(library.resolve())).round_blocks  # a bare name would be looked for among the system's libraries

    def __call__(self, target: Tensor, inner: Inner, which: Tensor, scale: float, form: Form) -> Found:
        n, card = len(target), target.device
        table, first = form.table(card), form.plain(target.abs().amax(-1), scale).int() - form.below
        target, which = target.contiguous(), which.int().contiguous()
        codes, places, values = torch.empty_like(target, dtype=torch.uint8), torch.empty_like(which), torch.empty_like(target)
        at = lambda t: ctypes.c_void_p(t.data_ptr())
        status = self.call(card.index, form.group, n, at(target), at(which), at(inner.lower), at(inner.weight), at(table), len(table), at(first), form.below + form.above + 1,
                           ctypes.c_float(scale), at(codes), at(places), at(values))
        if status:
            raise RuntimeError(f"rounding.cu: CUDA error {status}")
        return codes, places, values


def cost(error: Tensor, into: Tensor, out: Tensor) -> float:
    """trace(E' out E in), without damping. `out` may be a square or its diagonal."""
    left = out[:, None] * error if out.ndim == 1 else out @ error
    return float((left * (error @ into)).sum(dtype=torch.double))


def together(rows: int, most: int = 64) -> int:
    """How many neighbouring rows are rounded at once, as if they did not feel each other: a sixty-fourth of the matrix at most. One at a time gains nothing in KL, a
    sixteenth loses 7 % (T49)."""
    n = 1
    while 2 * n <= min(most, rows // 64) and rows % (2 * n) == 0:
        n *= 2
    return n


@torch.no_grad()
def rounded(weight: Tensor, into: Tensor, out: Tensor | None, scale: float | None = None, form: Form = NVFP4, damp: float = 0.01, damp_out: float = 1.0, shrink: float = 0.0,
            shrink_out: float = 0.0, room: float = 1.25, by: Callable[[Tensor, Inner, Tensor, float, Form], Found] = in_torch) -> Blocks:
    """`weight` [rows, columns] in `form`; without `out` the rows do not feel each other. `scale` is that of the matrix, by default its largest weight's; NVFP4's is given
    `room` above it, for what the errors add."""
    rows, columns = weight.shape
    group = form.group
    scale = form.matrix_scale(weight) if scale is None else scale
    if form is NVFP4:
        scale *= room
    weight = weight.float()
    lower, between = halves(into, group, damp, shrink)
    inner = Inner.of(between)
    high = rows if out is None else together(rows)
    tall = None if out is None else halves(out, high, damp_out, shrink_out)[0]
    down, across = rows // high, columns // group
    target = weight.clone()  # what a block should become once the errors before it are known
    felt = torch.zeros_like(weight)  # the part of that which comes from later rows
    codes = torch.empty(rows, columns, dtype=torch.uint8, device=weight.device)
    places = torch.empty(rows, across, dtype=torch.long, device=weight.device)
    blocks = lambda t, wide: t.view(down, high, across, wide)
    for step in range(down + across - 1):
        r = torch.arange(max(0, step - across + 1), min(down, step + 1), device=weight.device)
        c = across - 1 - (step - r)
        r = down - 1 - r
        want = blocks(target, group)[r, :, c]  # [places, rows together, group]
        code, place, value = by(want.reshape(-1, group), inner, c.repeat_interleave(high), scale, form)
        blocks(codes, group)[r, :, c] = code.view_as(want)
        blocks(places, 1)[r, :, c, 0] = place.view(want.shape[:2]).long()
        error = blocks(weight, group)[r, :, c] - value.view_as(want)
        # To the earlier columns of the same rows.
        target.view(down, high, columns)[r] += (error + blocks(felt, group)[r, :, c]) @ lower.view(across, group, columns)[c]
        # To the earlier rows of the same columns.
        if tall is not None:
            up = (tall.view(down, high, rows)[r].mT @ error).transpose(0, 1)  # [rows, places, group]
            felt.view(rows, across, group)[:, c] += up
            target.view(rows, across, group)[:, c] += up
    if int(places.min()) < 0 or not bool(target.isfinite().all()):
        raise ArithmeticError("the squares or the weights hold what is no number")
    return Blocks(form, codes, (places + form.first).to(torch.uint8), scale)
