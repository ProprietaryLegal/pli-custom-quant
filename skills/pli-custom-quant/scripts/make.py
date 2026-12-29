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
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from allocate import Choice, select
from fourbit import FORMS, NVFP4, Blocks, Eight, Form, eight, searched, spoiled
from prices import Squares
from rounding import OnCard, in_torch, rounded
from walk import Checkpoint

RULES = ("plain", "searched", "one", "both", "spoiled")
ALONE = r"(^|\.)(gate|router|lm_head|embed_tokens|word_embeddings|wte|tok_embeddings|embed_out)\.weight$"  # routers, the head and the words' table stay as they are
BESIDES = {"w3": "w1", "up_proj": "gate_proj", "k_proj": "q_proj", "v_proj": "q_proj"}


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


def choose(source: Checkpoint, told: dict[str, Any], keep: re.Pattern[str], forms: list[str], budget: int | None) -> dict[str, str]:
    """The form of every matrix by its key and layer: the first of `forms`, or with a budget for all weights in bytes those that cost the fewest nats together."""
    out, options, fixed = {}, [], sum(size_in_file(source, name) for name in source.names)
    every = lots(told["matrices"])
    for lot, some in every.items():
        if any(keep.search(name) for one in some for name, _, _ in one["parts"]) or any(form not in one["nats"] for one in some for form in forms):
            continue
        out[lot] = forms[0]
        now = sum(size_in_file(source, name) for one in some for name, _, _ in one["parts"])
        fixed -= now
        options.append(Choice(lot, "kept", (now,), 0.0))
        for form in forms:
            size = sum(FORMS[form].size(one["rows"], one["columns"]) if form in FORMS else one["rows"] * one["columns"] + 4 for one in some)
            options.append(Choice(lot, form, (size,), sum(one["nats"][form] for one in some)))
    if budget is not None:
        if budget <= fixed:
            raise ValueError(f"infeasible: what is never rounded takes {fixed} bytes, the budget is {budget}")
        out = {one.unit: one.form for one in select(options, (budget - fixed,))}
    return out


def run(o: argparse.Namespace) -> None:
    begin = time.time()
    source, told = Checkpoint(o.model), json.loads((o.squares / "prices.json").read_text())
    keep = re.compile(o.keep if o.only_keep else f"{ALONE}|{o.keep}" if o.keep else ALONE)
    forms = o.forms.split(",")
    if unknown := set(forms) - {*FORMS, "fp8"}:
        raise ValueError(f"no such form: {', '.join(sorted(unknown))}")
    chosen = choose(source, told, keep, forms, o.budget)
    device = torch.device(o.device)
    by = OnCard(o.program) if o.program else in_torch
    options = {key: str(getattr(o, key)) for key in ("model", "squares", "rule", "forms", "keep", "only_keep", "budget", "damp", "damp_out", "borrow")} | {"chosen": chosen}
    o.out.mkdir(parents=True, exist_ok=True)
    start = o.out / "options.json"
    if start.exists() and json.loads(start.read_text()) != options:
        raise ValueError(f"{o.out} was begun with other options; take a new folder")
    start.write_text(json.dumps(options, indent=0))
    places = told["places"]

    def one_matrix(one: dict[str, Any], weight: Tensor, squares: Squares, form: str, scale: float | None) -> tuple[Blocks | Eight, dict[str, float]]:
        nats = lambda made: squares.nats(weight, made, places)
        if form == "fp8":
            made: Blocks | Eight = eight(weight, scale)
            return made, {"made": nats(made)}
        blocks: Form = FORMS[form]
        plain, best = (searched(weight, heavy, scale, blocks, plain=heavy is None) for heavy in (None, squares.into.diagonal()))
        if o.rule in ("one", "both"):
            made = rounded(weight, squares.into, squares.out if o.rule == "both" and squares.out.ndim == 2 else None, scale, blocks, o.damp, o.damp_out, by=by)
        else:
            made = {"plain": plain, "searched": best, "spoiled": spoiled(plain)}[o.rule]
        return made, {"plain": nats(plain), "searched": nats(best), "made": nats(made)}

    layers: dict[int | None, list[dict[str, Any]]] = {}
    for one in told["matrices"]:
        layers.setdefault(one["layer"], []).append(one)
    if told["tied"] and layers.get(None) and chosen.get(joined(layers[None][0]["parts"][0][0]), "kept") != "kept":
        raise ValueError("this model's table of words is its head as well; keep it")
    for number, some in layers.items():
        name = "outside" if number is None else f"layer-{number:03}"
        done, note = o.out / f"{name}.safetensors", o.out / f"{name}.json"
        if note.exists():
            continue
        held = load_file(o.squares / done.name)
        tensors: dict[str, Tensor] = {}
        costs: dict[str, dict[str, Any]] = {}
        for lot, members in lots(some).items():
            form = chosen.get(lot, "kept")
            if form == "kept":
                continue
            weights = [torch.cat([source.tensor(part[0]) for part in one["parts"]]).to(device).float() for one in members]
            largest = max(float(w.abs().max()) for w in weights)
            scale = largest / (6 * 448) if form == NVFP4.name else largest / 448 if form == "fp8" and len(weights) > 1 else None
            made = []
            for one, weight in zip(members, weights):
                squares = Squares.unpacked(held, one["matrix"], device)
                bank = one["matrix"].partition("[")[0]
                if f"{bank}[*]|told" in held:
                    squares = squares.with_average(Squares.unpacked(held, f"{bank}[*]", device), o.borrow)
                got, nats = one_matrix(one, weight, squares, form, scale)
                made.append(got)
                for part, first, last in one["parts"]:
                    tensors |= got.rows(first, last).published(part.removesuffix(".weight"))
                    costs[part] = {"form": form, "with": f"{number} {one['matrix']}", **nats}
            if form in (NVFP4.name, "fp8") and len({m.matrix_scale for m in made}) != 1:
                raise ArithmeticError(f"{lot}: more than one matrix scale")
        save_file({key: value.contiguous() for key, value in tensors.items()}, done)
        note.write_text(json.dumps(costs, indent=0))
        sums = {rule: sum({c["with"]: c.get(rule, c["made"]) for c in costs.values()}.values()) for rule in ("plain", "searched", "made")}
        print(f"{time.time() - begin:6.0f} s {name}: {len(costs)} matrices, nats foretold: plain {sums['plain']:.2e}, searched {sums['searched']:.2e}, {o.rule} {sums['made']:.2e}", flush=True)
    every: dict[str, dict[str, Any]] = {}
    for note in sorted(o.out.glob("*.json")):
        if note.name not in ("options.json", "made.json"):
            every |= json.loads(note.read_text())
    total = sum({c["with"]: c["made"] for c in every.values()}.values())
    plain = {name: size_in_file(source, name) for name in source.names if name not in every}
    with_scales = sum(p.stat().st_size for p in o.out.glob("*.safetensors"))
    (o.out / "made.json").write_text(json.dumps({"options": options, "foretold": total, "matrices": every}, indent=0))
    print(f"DONE {o.rule}: {dict(Counter(c['form'] for c in every.values()))} rounded, {len(plain)} weights kept; {(with_scales + sum(plain.values())) / 1e9:.3f} GB with them; "
          f"foretold KL {total:.4f}; {time.time() - begin:.0f} s")


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("make", help="round the matrices", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common(p)
    p.add_argument("--squares", type=Path, required=True, help="the folder that prices made")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule", choices=RULES, default="both")
    p.add_argument("--forms", default="nvfp4", help="nvfp4, mxfp4, fp8. With --budget several, by commas: each lot of matrices gets one of them or stays as it is")
    p.add_argument("--budget", type=int, help="bytes for all weights together")
    p.add_argument("--keep", default="", help="a pattern: matrices left as they are, beside routers, head and table of words")
    p.add_argument("--only-keep", action="store_true", help="keep what --keep names and nothing else")
    p.add_argument("--damp", type=float, default=0.01, help="share of the mean added to every column's energy")
    p.add_argument("--damp-out", type=float, default=1.0, help="the same for the rows, whose square is far less certain")
    p.add_argument("--borrow", type=float, default=256, help="reads of the layer's average expert mixed into every expert")
    p.add_argument("--program", type=Path, help="rounding.cu, compiled: the same on a card, many times faster")
    p.set_defaults(run=run)
