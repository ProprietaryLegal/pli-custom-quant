# SPDX-License-Identifier: Apache-2.0
"""What an error in each matrix does to the model's answers, in nats of KL(original, changed) a place.

One pass forward and one back. At every counted place a word is drawn from the original's own chances, and the gradient of its log chance goes back through all layers. For a
matrix that reads x and is sent back d at the same place, `in` is the sum of |d|^2 x x', `out` the sum of |x|^2 d d', `mass` the sum of |d|^2 |x|^2. An error E then costs about
trace(E' out E in) / (2 mass places) nats a place (YAQA, arXiv 2505.22988, sketch A after its first round).

With --most NATS a place counts at most for about what it can really cost. Plain rounding of the matrix, a random error of mean square s, costs it c = s |x|^2 |d|^2 / 2 nats by
the squares; it gets the weight 1 / (1 + c / NATS) in `in`, `out` and `mass`. A few places with a huge gradient, as before a norm of a tiny output, then do not rule a matrix.

The squares go into a file a layer, one triangle of each in FP32: about 2 x (rows^2 + columns^2) bytes a matrix. prices.json holds the prices. With --device cuda:0,cuda:1 every
card takes its share of the texts, and the squares are added up. So are those of more texts: with --onto they go into the files that lie there, each of which says whose texts it
holds; `make --squares ONE TWO` adds up folders that lie side by side. Either way they must be of the same weights, taken alike, and no text may be in twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import reduce
from pathlib import Path
from statistics import median
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

from fourbit import FORMS, Rounded, eight, int8, searched, size_of, slices
from rounding import cost
from several import Share
from several import run as on_all
from texts import collections
from walk import Checkpoint, Matrix, Part, Walk, Watch, product

LOUD = 100.0  # the largest number of a factor in FP16: far from its end, and what is a billionth of it is still held
WIDEST = 32768  # a side with more rows than this, such as the head's words, keeps only its diagonal
ENOUGH = 35  # places for each column of a matrix: four times as many bring 3 to 6 % more (T24, T31, T56), a third of them is learnt by heart (T51, T54)
HEAD, TABLE = Matrix("head"), Matrix("table")


@dataclass
class Squares:
    into: Tensor  # [columns, columns]
    out: Tensor  # [rows, rows], or its diagonal [rows]
    mass: float = 0.0
    reads: int = 0
    limit: float = 0.0  # |x|^2 |d|^2 of a place that is counted half; 0: every place counts in full
    seen: list[Tensor] = field(default_factory=list)  # |x|^2 |d|^2 of every place, before the limit

    @classmethod
    def blank(cls, rows: int, columns: int, device: torch.device, limit: float = 0.0) -> Squares:
        return cls(torch.zeros(columns, columns, device=device), torch.zeros((rows,) if rows > WIDEST else (rows, rows), device=device), limit=limit)

    def add(self, x: Tensor, d: Tensor) -> None:
        """Places [n, columns] and what was sent back to them [n, rows]."""
        half, x, d = x.dtype == torch.half, x.float(), d.float()
        of_d, of_x = d.square().sum(-1, keepdim=True), x.square().sum(-1, keepdim=True)
        self.seen.append((of_d.double() * of_x)[:, 0])
        if self.limit:
            weight = 1 / (1 + self.seen[-1][:, None] / self.limit)
            of_d, of_x = (of_d * weight).float(), (of_x * weight).float()
        square(self.into, x * of_d.sqrt(), half)
        if self.out.ndim == 1:
            self.out += (d.square() * of_x).sum(0)
        else:
            square(self.out, d * of_x.sqrt(), half)
        self.mass += float((self.seen[-1] * weight[:, 0]).sum() if self.limit else (of_d.double() * of_x).sum())
        self.reads += len(x)

    def summed(self, share: Share) -> None:
        """What all processes saw, each its share of the texts."""
        told = torch.tensor([self.mass, self.reads], dtype=torch.double, device=self.into.device)
        share.add_up(self.into, self.out, told)
        self.mass, self.reads = float(told[0]), int(told[1])
        if share.of > 1:
            seen = torch.cat([torch.zeros(0, dtype=torch.double, device=self.into.device), *self.seen])
            many = torch.zeros(share.of, dtype=torch.long, device=self.into.device)
            many[share.number] = len(seen)
            share.add_up(many)
            every, start = torch.zeros(int(many.sum()), dtype=torch.double, device=self.into.device), int(many[: share.number].sum())
            every[start : start + len(seen)] = seen
            share.add_up(every)
            self.seen = [every]

    def loud(self) -> dict[str, float]:
        """Shares of the mass before the limit: of the loudest place, of the loudest thousandth and hundredth of the places; and the share that the limit took."""
        seen = torch.cat(self.seen).sort(descending=True).values if self.seen else torch.zeros(0)
        whole = float(seen.sum())
        if not whole:
            return {}
        first = {name: float(seen[: max(1, round(len(seen) * part))].sum()) / whole for name, part in (("place", 0.0), ("thousandth", 0.001), ("hundredth", 0.01))}
        return first | {"taken": 1 - self.mass / whole if self.limit else 0.0}

    def with_average(self, average: Squares, borrow: float) -> Squares:
        """A rare expert's squares know too little. They are given what `borrow` reads of its layer's average expert would have added."""
        share = borrow / max(average.reads, 1)
        return Squares(self.into + share * average.into, self.out + share * average.out, self.mass + share * average.mass, self.reads)

    def nats(self, weight: Tensor, made: Rounded, places: int) -> float:
        """What `made` in the place of `weight` costs a place. Rows that do not feel each other are taken by slices: such a matrix is large."""
        if not self.mass:
            return 0.0
        high = len(weight) if self.out.ndim == 2 else slices(weight.shape[1])
        parts = (slice(at, min(at + high, len(weight))) for at in range(0, len(weight), high))
        sum_of = sum(cost(weight[here].float() - made.rows(here.start, here.stop).dense(), self.into, self.out if self.out.ndim == 2 else self.out[here]) for here in parts)
        return sum_of / (2 * self.mass * places)

    def packed(self, key: str) -> dict[str, Tensor]:
        told = torch.tensor([self.mass, self.reads], dtype=torch.double)
        return {f"{key}|told": told} | {f"{key}|{side}": (folded(held) if held.ndim == 2 else held).contiguous().cpu() for side, held in (("in", self.into), ("out", self.out))}

    @classmethod
    def unpacked(cls, held: dict[str, Tensor], key: str, device: torch.device | str) -> Squares:
        into, out = (held[f"{key}|{side}"].to(device) for side in ("in", "out"))
        mass, reads = held[f"{key}|told"].tolist()
        return cls(unfolded(into), unfolded(out) if out.ndim == 2 else out, mass, int(reads))


def folded(square: Tensor) -> Tensor:
    """One triangle of a symmetric square [n, n], n even, as [n + 1, n / 2]: the left half's lower triangle, and the lower right quarter's turned into the room above it. In
    full FP32: where one column is a thousand times as loud as the others, FP16 would leave a square no factorization accepts."""
    if len(square) % 2:
        square = torch.nn.functional.pad(square, (0, 1, 0, 1), value=torch.nan)
    n, k = len(square), len(square) // 2
    out = square.new_empty(n + 1, k)
    out[1:] = square[:, :k]
    out[:k] = out[:k].tril(-1) + square[k:, k:].triu()
    return out


def unfolded(held: Tensor) -> Tensor:
    n, k = len(held) - 1, held.shape[1]
    out = held.new_empty(n, n)
    lower = held[1 : k + 1].tril()
    out[:k, :k] = lower + lower.tril(-1).mT
    out[k:, :k], out[:k, k:] = held[k + 1 :], held[k + 1 :].mT
    upper = held[:k].triu()
    out[k:, k:] = upper + upper.triu(1).mT
    odd = bool(out[-1, -1].isnan())
    return out[: n - odd, : n - odd]


def square(to: Tensor, y: Tensor, half: bool) -> None:
    """to += y' y."""
    size = float(y.abs().max()) / LOUD if half and len(y) else 1.0
    if len(y) and size > 0:
        y = (y / size).half() if half else y
        product(y, y, turn_a=True, out=to, factor=size**2, keep=1.0)


def average(squares: list[Squares]) -> Squares:
    """Of a layer's experts: the sum, which `with_average` divides by its reads."""
    out = Squares(torch.zeros_like(squares[0].into), torch.zeros_like(squares[0].out))
    for one in squares:
        out.into += one.into
        out.out += one.out
        out.mass += one.mass
        out.reads += one.reads
    return out


def limit_of(weight: Tensor, most: float) -> float:
    """|x|^2 |d|^2 of the place that plain rounding of this matrix costs `most` nats: where s |x|^2 |d|^2 / 2 = most."""
    if not most:
        return 0.0
    form = FORMS["nvfp4"]
    made: Rounded = searched(weight, form=form, plain=True) if weight.shape[1] % form.group == 0 else eight(weight)
    high = slices(weight.shape[1])
    lost = sum(float((weight[at : at + high].float() - made.rows(at, min(at + high, len(weight))).dense()).double().square().sum()) for at in range(0, len(weight), high))
    return 2 * most * weight.numel() / lost if lost else 0.0


def forms_of(weight: Tensor, squares: Squares, places: int) -> dict[str, float]:
    """Nats a place that each form would cost, the four-bit ones with plain and with searched scales."""
    out = {"fp8": squares.nats(weight, eight(weight), places), "int8": squares.nats(weight, int8(weight, squares.into.diagonal()), places)}
    for name, form in FORMS.items():
        if weight.shape[1] % form.group == 0:
            out[f"{name} plain"] = squares.nats(weight, searched(weight, form=form, plain=True), places)
            out[name] = squares.nats(weight, searched(weight, squares.into.diagonal(), form=form), places)
    return out


def load_texts(path: Path, first: int | None = None) -> tuple[Tensor, Tensor]:
    held = load_file(path)
    return held["tokens"].long()[:first], held["counted"].float()[:first]


def may_add_up(one: dict[str, Any], other: dict[str, Any]) -> None:
    """Squares add up if they are of the same weights, were taken alike, and no text is in both."""
    if "marks" not in one or "marks" not in other:
        raise ValueError("squares made by an older version do not say of which weights and texts they are: nothing can be added to them")
    if one["weights"] != other["weights"]:
        raise ValueError(f"the squares of {one['texts']} are of other weights ({one['model']}) than those of {other['texts']} ({other['model']})")
    for key in ("most", "borrow"):
        if one[key] != other[key]:
            raise ValueError(f"the squares of {one['texts']} were taken with --{key} {one[key]:g}, those of {other['texts']} with {other[key]:g}: take them alike")
    if twice := {*one["marks"]} & {*other["marks"]}:
        raise ValueError(f"{len(twice)} of the {len(other['marks'])} texts of {other['texts']} are in {one['texts']} already: take only new ones")


def both_told(one: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """prices.json of squares that were added up: places and reads add up as if all texts had been read at once; the prices are the mean of both, by places."""
    may_add_up(one, other)
    of = lambda told: {(each["layer"], each["matrix"]): each for each in told["matrices"]}
    mine, more, places = of(one), of(other), one["places"] + other["places"]
    if mine.keys() != more.keys():
        raise ValueError(f"the squares of {one['texts']} and of {other['texts']} are not those of the same matrices: only those of one model add up")
    mean = lambda key, form: (one["places"] * mine[key]["nats"][form] + other["places"] * more[key]["nats"][form]) / places
    matrices = [each | {"reads": each["reads"] + more[key]["reads"], "nats": {form: mean(key, form) for form in each["nats"]}} for key, each in mine.items()]
    names = {key: sorted({*one[key], *other[key]}) for key in ("sets", "marks", "collections")}
    return other | names | {"texts": f"{one['texts']} {other['texts']}", "places": places, "matrices": matrices}


def sets_in(file: Path) -> list[str]:
    """Whose texts a file of squares holds; none are named in older ones."""
    with safe_open(file, "pt") as held:
        return sorted(json.loads((held.metadata() or {}).get("sets", "[]")))


def record_of(folder: Path, but: str = "") -> dict[str, Any]:
    """prices.json of a folder whose files all hold the texts it names; `but` is the set that is just being laid onto them."""
    told: dict[str, Any] = json.loads((folder / "prices.json").read_text())
    for file in sorted(folder.glob("*.safetensors")):
        if odd := ({*sets_in(file)} ^ {*told.get("sets", [])}) - {but}:
            raise ValueError(f"{file} and prices.json do not hold the same texts: a run of prices --onto with {', '.join(sorted(odd))} was broken off. Start that one again first")
    return told


def told_by(folders: list[Path]) -> dict[str, Any]:
    """What prices.json says, of several folders together."""
    return reduce(both_told, map(record_of, folders))


def added(held: dict[str, Tensor], file: Path) -> dict[str, Tensor]:
    more = load_file(file)
    for key, value in held.items():
        value += more.pop(key)
    return held


def held_by(folders: list[Path], name: str) -> dict[str, Tensor]:
    """One file of squares, summed over the folders: what all their texts together would have left."""
    return reduce(added, (folder / name for folder in folders[1:]), load_file(folders[0] / name))


def lay(held: dict[str, Tensor], file: Path, who: str, onto: bool) -> None:
    """One file of squares, with the name of its texts at the head. `onto`: into the one that lies there, unless a run that was broken off has done it."""
    names = sets_in(file) if onto else []
    if who in names:
        return
    beside = file.with_suffix(".new")
    save_file(added(held, file) if onto else held, beside, metadata={"sets": json.dumps([*names, who])})
    beside.replace(file)


def kind(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".*", name.removesuffix(".weight"))


def reads_of(told: dict[str, Any]) -> dict[str, float]:
    """How often a matrix of the files is read whole for one word: once in a dense layer, more seldom in an expert, never where it is only the table of words."""
    said = next(one["reads"] for one in told["matrices"] if one["matrix"] == str(TABLE))
    return {name: float(told["tied"]) if one["matrix"] == str(TABLE) else one["reads"] / said for one in told["matrices"] for name, _, _ in one["parts"]}


def show(told: dict[str, Any]) -> None:
    """The kinds of matrices, the dearest first: what four bits cost there, what a gigabyte saved costs, and how much of it is read for each word."""
    rows: dict[str, list[float]] = {}
    read = reads_of(told)
    for one in told["matrices"]:
        form = next((f for f in FORMS if f in one["nats"]), None)
        name = " + ".join(dict.fromkeys(kind(part[0]) for part in one["parts"]))
        row = rows.setdefault(name, [0, 0, 0, 0, 0, 0])
        size = one["rows"] * one["columns"]
        saved = 2 * size - size_of(form or "fp8", one["rows"], one["columns"])
        for i, value in enumerate((1, size, one["nats"][form or "fp8"], one["nats"]["fp8"], saved, 2 * size * read[one["parts"][0][0]])):
            row[i] += value
    print(f"{'matrices':60} {'count':>5} {'million weights':>15} {'nats, 4 bits':>12} {'nats, FP8':>10} {'nats a GB saved':>15} {'GB read a word':>14}")
    for name, (count, size, four, fp8, saved, a_word) in sorted(rows.items(), key=lambda item: -item[1][2] / item[1][4]):
        print(f"{name:60} {count:5.0f} {size / 1e6:15.1f} {four:12.5f} {fp8:10.6f} {four / saved * 1e9:15.4f} {a_word / 1e9:14.4f}")


def fed(told: dict[str, Any], times: float = 1.0) -> str:
    """For a person: from how many places a column learns in the kind of matrix that has the fewest, of experts the middle one; or would, from `times` as much text."""
    kinds: dict[str, list[float]] = {}
    for one in told["matrices"]:
        if one["matrix"] != str(TABLE):
            kinds.setdefault(kind(one["parts"][0][0]), []).append(times * one["reads"] / one["columns"])
    places, name = min((median(some), name) for name, some in kinds.items())
    return f"Text: a column of {name} learns from {places:.0f} places" + (f", fewer than the {ENOUGH} it wants. Trust them less, as gauge says; more text comes second." if places < ENOUGH else ".")


def spread(depth: int, count: int = 4) -> list[int]:
    """The middles of so many equal parts of the way. Never the ends alone: the last layer is unlike all others, and with it four layers named the wrong setting (T33)."""
    return sorted({int((i + 0.5) * depth / count) for i in range(count)})


def show_loud(matrices: list[dict[str, Any]], most: float, lines: int = 10) -> None:
    """How much of a matrix's mass a few places hold: the matrices where a thousandth of them holds most. Of a bank's experts the loudest one speaks."""
    rows: dict[tuple[int, str], dict[str, float]] = {}
    for one in matrices:
        if one["loud"]:
            key = (-1 if one["layer"] is None else one["layer"], one["matrix"].partition("[")[0])
            rows[key] = max(rows.get(key, one["loud"]), one["loud"], key=lambda loud: loud["thousandth"])
    print(f"{f'the loudest {min(lines, len(rows))} of {len(rows)}: share of the mass held by':60} {'the loudest place':>18} {'0.1 % of places':>16} {'1 %':>8} {f'taken by --most {most:g}':>22}")
    for (layer, name), loud in sorted(rows.items(), key=lambda row: -row[1]["thousandth"])[:lines]:
        print(f"{'' if layer < 0 else layer:>4} {name:55} {loud['place']:18.4f} {loud['thousandth']:16.4f} {loud['hundredth']:8.4f} {loud['taken']:22.4f}")
    if len(rows) > lines:
        print("     all of them: `loud` in prices.json")


def run(o: argparse.Namespace) -> None:
    if len(devices := o.device.split(",")) > 1:
        return on_all(devices)
    begin, share = time.time(), Share.mine()
    first = share.number == 0
    say = lambda *words: print(f"{time.time() - begin:6.0f} s", *words, flush=True) if first else None
    homes = sorted(collections(o.texts))
    tokens, counted = load_texts(o.texts, o.first)
    marks = [hashlib.sha256(text.numpy().tobytes()).hexdigest()[:12] for text in tokens]
    who = f"{o.texts.stem} {hashlib.sha256(' '.join(marks).encode()).hexdigest()[:12]}"
    source = Checkpoint(o.model)
    told: dict[str, Any] = {"sets": [who], "marks": marks, "weights": source.mark(), "model": str(o.model), "texts": str(o.texts), "collections": homes, "borrow": o.borrow, "most": o.most}
    before = record_of(o.out, who) if o.onto else {}
    if before:
        may_add_up(before, told)
    if len(tokens) < share.of:
        raise ValueError(f"{len(tokens)} texts for {share.of} cards")
    places = int(counted.sum())
    dice = [torch.Generator(o.device).manual_seed(o.seed * 1_000_003 + text) for text in range(len(tokens)) if share.takes(text)]  # one a text: the draw does not depend on who draws
    tokens, counted = tokens[share.number :: share.of], counted[share.number :: share.of]
    walk = Walk(o.model, source, o.device, o.fast)
    say(f"layer by layer the scores are those of the whole model, within {walk.prove(tokens):.2g}; not read: {len(walk.unread)} weights")
    share.meet(walk.device)
    if first and not o.onto:
        o.out.mkdir(parents=True, exist_ok=False)
    calls = walk.begin(tokens, o.rows)
    depth = len(walk.layers)
    priced = spread(depth) if o.few else range(depth)
    if o.onto and {one["layer"] for one in before["matrices"]} != {None, *priced}:
        raise ValueError(f"{o.out} does not hold the squares of just these layers")
    kept: dict[int, list[Tensor]] = {}
    for number in range(depth):
        if number % o.every == 0:
            kept[number] = [call.hidden for call in calls]
        walk.forward(number, calls)
    say(f"forward: {depth} layers, {tokens.numel()} words")

    # The head, and what it sends back.
    words = walk.head.weight.shape[0]
    head = Squares.blank(words, walk.head.weight.shape[1], walk.device, limit_of(walk.head.weight, o.most))
    at_once = max(1, (1 << 26) // words)
    back = []
    for call, masks in zip(calls, counted.split(o.rows)):
        sent = torch.zeros_like(call.hidden)
        for to_text, text, mask in zip(sent, call.hidden, masks):
            die = dice.pop(0)
            for to, some, counts in zip(to_text.split(at_once), text.split(at_once), mask.split(at_once)):
                leaf = some.to(walk.device).detach().requires_grad_()
                with torch.enable_grad():
                    score = walk.scores(leaf, lambda matrix, weight: head)
                    drawn = torch.multinomial(score.detach().softmax(-1), 1, generator=die)[:, 0]
                    (torch.nn.functional.cross_entropy(score, drawn, reduction="none") * counts.to(walk.device)).sum().backward()
                to.copy_(leaf.grad)
        back.append(sent)
    head.summed(share)
    matrices: list[dict[str, Any]] = []

    def price(matrix: Matrix, layer: int | None, parts: list[Part], weight: Tensor, squares: Squares, loud: dict[str, float], more: dict[str, float] | None = None) -> None:
        nats = {form: value + (more or {}).get(form, 0.0) for form, value in forms_of(weight, squares, places).items()}
        matrices.append({"matrix": str(matrix), "layer": layer, "parts": [[p.name, p.start, p.stop] for p in parts], "rows": len(weight), "columns": weight.shape[1],
                         "reads": squares.reads, "nats": nats, "loud": loud})

    tied = walk.head.weight.data_ptr() == walk.table.weight.data_ptr() or bool(walk.model.config.get_text_config().tie_word_embeddings)
    head_name = next((name for name in walk.where[None] if name.endswith("lm_head.weight")), "lm_head.weight")
    table_name = next(name for name in walk.where[None] if re.search(r"(embed_tokens|word_embeddings|wte|tok_embeddings)\.weight$", name))
    of_head = forms_of(walk.head.weight, head, places) if first else {}
    outside = head.packed(str(HEAD)) if first else {}
    say("the head is done")

    def layer_back(number: int, inputs: list[Tensor]) -> None:
        tapes: dict[Matrix, Squares] = {}

        def note(matrix: Matrix, weight: Tensor) -> Squares:
            if matrix not in tapes:
                tapes[matrix] = Squares.blank(weight.shape[0], weight.shape[1], walk.device, limit_of(weight, o.most))
            return tapes[matrix]

        parts = walk.parts(number)
        with walk.layer(number, "back") as parameters, Watch(parameters, note if number in priced else lambda *_: None):
            for call, x, d in zip(calls, inputs, back):
                leaf = x.to(walk.device).detach().requires_grad_()
                with torch.enable_grad():
                    (sent,) = torch.autograd.grad(walk.step(number, call, leaf), leaf, d.to(walk.device))
                d.copy_(sent)
            if number not in priced:
                return
            if share.of > 1:
                for matrix in parts:  # what this share has not seen another may have
                    note(matrix, parameters[matrix.parameter] if matrix.expert is None else parameters[matrix.parameter][matrix.expert])
                for matrix in sorted(tapes, key=str):
                    tapes[matrix].summed(share)
                for matrix in [m for m, seen in tapes.items() if not seen.reads]:
                    del tapes[matrix]
            if not first:
                return
            loud = {matrix: one.loud() for matrix, one in tapes.items()}
            held: dict[str, Tensor] = {}
            for bank in {matrix.parameter for matrix in tapes if matrix.expert is not None}:
                experts = {matrix: one for matrix, one in tapes.items() if matrix.parameter == bank}
                sum_of = average(list(experts.values()))
                held |= sum_of.packed(f"{bank}[*]")
                for matrix in parts:  # an expert nobody asked for in these texts is priced and rounded by the average alone
                    if matrix.parameter == bank and matrix not in tapes:
                        tapes[matrix] = Squares(torch.zeros_like(sum_of.into), torch.zeros_like(sum_of.out))
                for matrix in [m for m in tapes if m.parameter == bank]:
                    held |= tapes[matrix].packed(str(matrix))
                    tapes[matrix] = tapes[matrix].with_average(sum_of, o.borrow)
            for matrix, squares in tapes.items():
                if matrix.expert is None:
                    held |= squares.packed(str(matrix))
                weight = parameters[matrix.parameter]
                if matrix in parts:
                    price(matrix, number, parts[matrix], weight if matrix.expert is None else weight[matrix.expert], squares, loud.get(matrix, {}))
            silent = [str(matrix) for matrix in parts if matrix not in tapes]
        lay(held, o.out / f"layer-{number:03}.safetensors", who, o.onto)
        unseen = f"; no product seen with {silent}" if silent else ""
        say(f"back {number}: {len(tapes)} matrices, {sum(one['nats'].get('nvfp4', 0) for one in matrices if one['layer'] == number):.2e} nats in NVFP4 with searched scales{unseen}")

    for start in reversed(range(0, depth, o.every)):
        few = range(start, min(start + o.every, depth))
        inputs = {start: kept.pop(start)}
        for call, x in zip(calls, inputs[start]):
            call.hidden = x
        for number in few[:-1]:
            walk.forward(number, calls)
            inputs[number + 1] = [call.hidden for call in calls]
        for number in reversed(few):
            layer_back(number, inputs.pop(number))

    # What comes back to the words themselves. A row of their table is read alone, as often as its word is said; a loud place would rule this square as it would any other.
    heard = Squares.blank(1, walk.table.weight.shape[1], walk.device, limit_of(walk.table.weight, o.most))
    for call, d in zip(calls, back):
        sent = walk.words(call.tokens, d).float().flatten(0, 1)
        heard.add(sent, torch.ones(len(sent), 1, device=walk.device))
    heard.summed(share)
    said = torch.bincount(tokens.flatten(), minlength=len(walk.table.weight)).float().to(walk.device)
    share.add_up(said)
    table = Squares(heard.into, said, float(heard.reads), heard.reads)
    share.part()
    if not first:
        return
    whole = lambda name, weight: [Part(name, 0, len(weight))]
    price(TABLE, None, whole(table_name, walk.table.weight), walk.table.weight, table, heard.loud(), of_head if tied else None)
    if not tied:
        price(HEAD, None, whole(head_name, walk.head.weight), walk.head.weight, head, head.loud())
    lay(outside | table.packed(str(TABLE)), o.out / "outside.safetensors", who, o.onto)
    told |= {"places": places, "tied": tied, "matrices": sorted(matrices, key=lambda one: (one["layer"] is None, one["layer"] or 0))}
    told = both_told(before, told) if o.onto else told
    beside = o.out / "prices.new"
    beside.write_text(json.dumps(told, indent=0))
    beside.replace(o.out / "prices.json")
    show_loud(matrices, o.most)
    show(told)
    if not o.few:
        print(fed(told))
    card = f", at most {torch.cuda.max_memory_allocated(walk.device) / 2**30:.1f} GiB of the card" if walk.device.type == "cuda" else ""
    say(f"DONE {places} places, {len(matrices)} matrices{card}")


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("prices", help="nats of KL that each matrix costs in each form, by one pass forward and one back", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common(p)
    p.add_argument("--texts", type=Path, required=True, help="a set of the split `fit`, made by texts")
    p.add_argument("--out", type=Path, required=True, help="a new folder for the squares")
    p.add_argument("--every", type=int, default=1, help="keep what every so many layers read; more needs less memory and a second pass forward")
    p.add_argument("--borrow", type=float, default=256, help="reads of the layer's average expert mixed into every expert")
    p.add_argument("--most", type=float, default=0.0, help="nats that one place can cost at most, about; 0: no limit")
    p.add_argument("--first", type=int, help="only so many texts")
    p.add_argument("--onto", action="store_true", help="--out holds the squares of other texts already: add these to them, file by file, in the room of one set")
    p.add_argument("--few", action="store_true", help="the squares of four layers only: all that gauge needs of its texts")
    p.add_argument("--seed", type=int, default=1229)
    p.set_defaults(run=run)
