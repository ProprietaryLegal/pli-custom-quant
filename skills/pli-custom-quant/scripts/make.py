# SPDX-License-Identifier: Apache-2.0
"""Rounds a model's matrices and writes a folder: one file a layer, made.json with what each matrix was foretold to cost. judge.py reads it over the original, checkpoint.py
makes of both a model that others can load. A run that was broken off goes on where it stopped.

Rules, each more work than the one before:
  plain     the makers' rule: the largest weight of a block decides its scale
  searched  the scale with the smallest error, weighed by what each column reads
  one       searched, and every rounding error passed on to the later columns (GPTQ)
  both      the same, and passed on to the later rows as well (YAQA)
  spoiled   plain with every hundredth code one level too large, for trying the judge
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor

from allocate import Choice, select
from fourbit import EIGHTS, FORMS, NVFP4, Blocks, Eight, Form, Int8, eight, int8, searched, size_of, spoiled
from prices import HEAD, Squares, held_by, reads_of, told_by
from rounding import Found, Inner, OnCard, in_torch, rounded
from several import Share
from several import run as on_all
from walk import Checkpoint, spent

RULES = ("plain", "searched", "one", "both", "spoiled")
Program = Callable[[Tensor, Inner, Tensor, float, Form], Found]
ALONE = r"(^|\.)(gate|router|lm_head|embed_tokens|word_embeddings|wte|tok_embeddings|embed_out)\.weight$"  # routers, the head and the words' table stay as they are
BESIDES = {"w3": "w1", "up_proj": "gate_proj", "k_proj": "q_proj", "v_proj": "q_proj"}


@dataclass(frozen=True)
class Way:
    """A rule, and how far it trusts the squares: `damp` of the mean is added to every column's energy, `shrink` of what any two columns seem to have in common is taken off,
    which in few texts may be chance. `_out`: the same for the rows."""

    rule: str
    damp: float = 0.1
    damp_out: float = 1.0
    shrink: float = 0.0
    shrink_out: float = 0.0

    @classmethod
    def read(cls, words: str) -> Way:
        rule, *settings = words.split(",")
        held = {key.replace("-", "_"): float(value) for key, value in (one.split("=", 1) for one in settings)}
        if rule not in RULES or not held.keys() <= {"damp", "damp_out", "shrink", "shrink_out"}:
            raise ValueError(f"{words}: a way is one of {', '.join(RULES)}, then damp=NUMBER, damp-out=NUMBER, shrink=NUMBER, shrink-out=NUMBER, by commas")
        return cls(rule, **held)

    def options(self) -> str:
        """As `make` takes them."""
        used = {"one": {"--damp": self.damp, "--shrink": self.shrink},
                "both": {"--damp": self.damp, "--damp-out": self.damp_out, "--shrink": self.shrink, "--shrink-out": self.shrink_out}}.get(self.rule, {})
        return " ".join([f"--rule {self.rule}", *(f"{key} {value:g}" for key, value in used.items() if value or "shrink" not in key)])


@dataclass(frozen=True)
class More:
    """A budget: so many percent above what all weights take when the first form is everywhere."""

    percent: float

    def __str__(self) -> str:
        return f"+{self.percent:g}%"


def budget(words: str) -> int | More:
    return More(float(words[1:-1])) if words.startswith("+") and words.endswith("%") else int(words)


def joined(name: str) -> str:
    """Matrices that serving engines join into one have one matrix scale and one form: queries, keys and values (and a gate beside them), gate and up. The name of the lot."""
    stem, _, leaf = name.removesuffix(".weight").rpartition(".")
    if leaf == "gate_proj" and stem.endswith("attn"):
        leaf = "q_proj"
    return f"{stem}.{BESIDES.get(leaf, leaf)}"


def lots(matrices: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for one in matrices:
        out.setdefault(joined(one["parts"][0][0]), []).append(one)
    return out


def size_in_file(source: Checkpoint, name: str) -> int:
    kind, shape = source.form(name)
    return {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}[kind] * torch.Size(shape).numel()


def choose(source: Checkpoint, told: dict[str, Any], keep: re.Pattern[str], forms: list[str], budget: int | More | None, head: str = "") -> dict[str, str]:
    """The form of every matrix by its key and layer: the first of `forms`, or with a budget for all weights in bytes those that cost the fewest nats together."""
    out, options, fixed = {}, [], sum(size_in_file(source, name) for name in source.names)
    fits = lambda one, form: form in EIGHTS or one["columns"] % FORMS[form].group == 0
    every, given = lots(told["matrices"]), {}
    for lot, some in every.items():
        now = sum(size_in_file(source, name) for one in some for name, _, _ in one["parts"])
        size = lambda form: sum(size_of(form, one["rows"], one["columns"]) for one in some)
        if head and some[0]["matrix"] == str(HEAD):
            given[lot] = head
            fixed += size(head) - now
            continue
        if any(keep.search(name) for one in some for name, _, _ in one["parts"]) or not all(fits(one, form) for one in some for form in forms):
            continue
        out[lot] = forms[0]
        fixed -= now
        options.append(Choice(lot, "kept", (now,), 0.0))
        if budget is not None and not all(form in one["nats"] for one in some for form in forms):
            raise ValueError(f"these prices do not know all of {', '.join(forms)}: run prices again")
        options += [Choice(lot, form, (size(form),), sum(one["nats"].get(form, 0.0) for one in some)) for form in forms]
    if head and not given:
        raise ValueError("this model's head is its table of words: `untie` gives it one of its own")
    if budget is not None:
        room = round((1 + budget.percent / 100) * (fixed + sum(one.resources[0] for one in options if one.form == forms[0]))) if isinstance(budget, More) else budget
        if room <= fixed:
            raise ValueError(f"infeasible: what is never rounded takes {fixed} bytes, the budget is {room}")
        out = {one.unit: one.form for one in select(options, (room - fixed,))}
    return out | given


def weights_of(source: Checkpoint, lot: list[dict[str, Any]], form: str, device: torch.device) -> tuple[list[Tensor], float | None]:
    """The matrices of a lot, and the one matrix scale they share; None where each has its own."""
    weights = [torch.cat([source.tensor(part[0]) for part in one["parts"]]).to(device).float() for one in lot]
    largest = max(float(w.abs().max()) for w in weights)
    return weights, largest / (6 * 448) if form == NVFP4.name else largest / 448 if form == "fp8" and len(weights) > 1 else None


def squares_of(held: dict[str, Tensor], one: dict[str, Any], borrow: float, device: torch.device) -> Squares:
    squares, bank = Squares.unpacked(held, one["matrix"], device), one["matrix"].partition("[")[0]
    return squares.with_average(Squares.unpacked(held, f"{bank}[*]", device), borrow) if f"{bank}[*]|told" in held else squares


def by_rule(way: Way, weight: Tensor, squares: Squares, form: Form, scale: float | None, by: Program = in_torch) -> Blocks:
    """One matrix rounded by one of the rules above."""
    if way.rule in ("one", "both"):
        out = squares.out if way.rule == "both" and squares.out.ndim == 2 else None
        return rounded(weight, squares.into, out, scale, form, damp=way.damp, damp_out=way.damp_out, shrink=way.shrink, shrink_out=way.shrink_out, by=by)
    made = searched(weight, squares.into.diagonal() if way.rule == "searched" else None, scale, form, plain=way.rule != "searched")
    return spoiled(made) if way.rule == "spoiled" else made


def run(o: argparse.Namespace) -> None:
    begin = time.time()
    source, told = Checkpoint(o.model), told_by(o.squares)
    keep = re.compile(o.keep if o.only_keep else f"{ALONE}|{o.keep}" if o.keep else ALONE)
    forms = o.forms.split(",")
    if unknown := {*forms, *filter(None, [o.head])} - {*FORMS, *EIGHTS}:
        raise ValueError(f"no such form: {', '.join(sorted(unknown))}")
    chosen = choose(source, told, keep, forms, o.budget, o.head)
    devices, share = o.device.split(","), Share.mine()
    device = torch.device(devices[0])
    by, way = OnCard(o.program) if o.program else in_torch, Way(o.rule, o.damp, o.damp_out, o.shrink, o.shrink_out)
    told_apart = ("model", "rule", "forms", "head", "keep", "only_keep", "budget", "damp", "damp_out", "shrink", "shrink_out", "borrow")
    options: dict[str, Any] = {key: str(getattr(o, key)) for key in told_apart} | {"squares": " ".join(map(str, o.squares)), "chosen": chosen}
    o.out.mkdir(parents=True, exist_ok=True)
    start = o.out / "options.json"
    if start.exists() and json.loads(start.read_text()) != options:
        raise ValueError(f"{o.out} was begun with other options; take a new folder")
    if share.of == 1:
        start.write_text(json.dumps(options, indent=0))
    places = told["places"]

    def one_matrix(weight: Tensor, squares: Squares, form: str, scale: float | None) -> tuple[Blocks | Eight | Int8, dict[str, float]]:
        nats = lambda made: squares.nats(weight, made, places)
        if form in EIGHTS:
            made: Blocks | Eight | Int8 = eight(weight, scale) if form == "fp8" else int8(weight, squares.into.diagonal(), o.rule == "plain")
            return made, {"made": nats(made)}
        blocks = FORMS[form]
        plain, best = (by_rule(Way(rule), weight, squares, blocks, scale) for rule in ("plain", "searched"))
        made = {"plain": plain, "searched": best}.get(o.rule) or by_rule(way, weight, squares, blocks, scale, by)
        return made, {"plain": nats(plain), "searched": nats(best), "made": nats(made)}

    layers: dict[int | None, list[dict[str, Any]]] = {}
    for one in told["matrices"]:
        layers.setdefault(one["layer"], []).append(one)
    if told["tied"] and layers.get(None) and chosen.get(joined(layers[None][0]["parts"][0][0]), "kept") != "kept":
        raise ValueError("this model's table of words is its head as well; keep it")
    if len(devices) > 1:
        on_all(devices)  # each card makes its share of the layers; below they are found made
    for item, (number, some) in enumerate(layers.items()):
        name = "outside" if number is None else f"layer-{number:03}"
        done, note = o.out / f"{name}.safetensors", o.out / f"{name}.json"
        if note.exists() or not share.takes(item):
            continue
        tensors: dict[str, Tensor] = {}
        costs: dict[str, dict[str, Any]] = {}
        with spent("make", number, device):
            held = held_by(o.squares, done.name)
            for lot, members in lots(some).items():
                form = chosen.get(lot, "kept")
                if form == "kept":
                    continue
                weights, scale = weights_of(source, members, form, device)
                made = []
                for one, weight in zip(members, weights):
                    got, nats = one_matrix(weight, squares_of(held, one, o.borrow, device), form, scale)
                    made.append(got)
                    for part, first, last in one["parts"]:
                        tensors |= got.rows(first, last).published(part.removesuffix(".weight"))
                        costs[part] = {"form": form, "with": f"{number} {one['matrix']}", **nats}
                if form in (NVFP4.name, "fp8") and len({m.matrix_scale for m in made if not isinstance(m, Int8)}) != 1:
                    raise ArithmeticError(f"{lot}: more than one matrix scale")
            save_file({key: value.contiguous() for key, value in tensors.items()}, done)
        note.write_text(json.dumps(costs, indent=0))
        sums = {rule: sum({c["with"]: c.get(rule, c["made"]) for c in costs.values()}.values()) for rule in ("plain", "searched", "made")}
        print(f"{time.time() - begin:6.0f} s {name}: {len(costs)} matrices, nats foretold: plain {sums['plain']:.2e}, searched {sums['searched']:.2e}, {o.rule} {sums['made']:.2e}", flush=True)
    if share.of > 1:
        return
    every: dict[str, dict[str, Any]] = {}
    for note in sorted(o.out.glob("*.json")):
        if note.name not in ("options.json", "made.json"):
            every |= json.loads(note.read_text())
    total = sum({c["with"]: c["made"] for c in every.values()}.values())
    plain = {name: size_in_file(source, name) for name in source.names if name not in every}
    with_scales = sum(p.stat().st_size for p in o.out.glob("*.safetensors"))
    size = with_scales + sum(plain.values())
    read = reads_of(told)  # norms are read as well; what else is not in the prices, such as eyes, is not
    a_word = sum(read.get(name, float(len(source.form(name)[1]) == 1)) * (size_of(every[name]["form"], *source.form(name)[1]) if name in every else plain[name]) for name in source.names)
    held_in: Counter[str] = Counter()  # how many weights of the layers have which form
    for name in {name for one in told["matrices"] if one["layer"] is not None for name, _, _ in one["parts"]}:
        held_in[every[name]["form"] if name in every else "kept"] += math.prod(source.form(name)[1])
    shares = {form: count / held_in.total() for form, count in held_in.most_common()}
    (o.out / "made.json").write_text(json.dumps({"options": options, "foretold": total, "bytes": size, "read": a_word, "shares": shares, "matrices": every}, indent=0))
    print(f"DONE {o.rule}: {dict(Counter(c['form'] for c in every.values()))} rounded, {len(plain)} weights kept; of the layers' weights {', '.join(f'{form} {part:.0%}' for form, part in shares.items())}; "
          f"{size / 1e9:.3f} GB with them, {a_word / 1e9:.3f} read for each word; foretold KL {total:.4f}; {time.time() - begin:.0f} s")


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("make", help="round the matrices", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common(p)
    p.add_argument("--squares", type=Path, nargs="+", required=True, help="the folder that prices made. Several, of one model and several sets of texts, are added up")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule", choices=RULES, default="both")
    p.add_argument("--forms", default="nvfp4", help="nvfp4, mxfp4, fp8, int8. With --budget several, by commas: each lot of matrices gets one of them or stays as it is")
    p.add_argument("--head", default="", help="a form for the head, which else stays as it is: it is read whole for every word")
    p.add_argument("--budget", type=budget, help="bytes for all weights together, or +3%%: so much more than with the first form everywhere")
    p.add_argument("--keep", default="", help="a pattern: matrices left as they are, beside routers, head and table of words")
    p.add_argument("--only-keep", action="store_true", help="keep what --keep names and nothing else")
    p.add_argument("--damp", type=float, default=0.1, help="share of the mean added to every column's energy: the more, the less the texts are trusted")
    p.add_argument("--damp-out", type=float, default=1.0, help="the same for the rows, whose square is far less certain")
    p.add_argument("--shrink", type=float, default=0.0, help="share of what any two columns seem to have in common that is taken off")
    p.add_argument("--shrink-out", type=float, default=0.0, help="the same for the rows")
    p.add_argument("--borrow", type=float, default=256, help="reads of the layer's average expert mixed into every expert")
    p.add_argument("--program", type=Path, help="rounding.cu, compiled: the same on a card, many times faster")
    p.set_defaults(run=run)
