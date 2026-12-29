# SPDX-License-Identifier: Apache-2.0
"""Which rule and which damping? Four layers are rounded in every way that is asked for, and each way is priced by the squares of OTHER texts than those it was rounded by.

A forecast by the rounding's own texts flatters the way that fits them best and picks the wrong one. By eight texts kept aside, on four layers, each way's forecast against the
usual one was within 5 % of what the judge said, for all eight ways that were judged (T33). So the usual way stays unless another is foretold more than 5 % closer.

    prices --model M --texts aside.safetensors --few --out aside
    gauge  --model M --squares squares --other aside [WAY ...]

A WAY is a rule with its settings: one   both   both,damp-out=0.1   one,damp=0.05. Without any, eight are tried. `trials` does all this by itself where its plan names `aside`.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from fourbit import FORMS
from make import ALONE, RULES, by_rule, choose, lots, squares_of, weights_of
from prices import spread
from rounding import OnCard, in_torch
from several import Share
from several import run as on_all
from walk import Checkpoint, spent

USUAL = ("one", "one,damp=0.05", "both,damp-out=0.1", "both,damp-out=1", "both,damp-out=10", "both,damp=0.05,damp-out=0.1", "both,damp=0.05,damp-out=1", "both,damp=0.05,damp-out=10")
LEVEL = 0.05  # how far a forecast was from the judge at most


@dataclass(frozen=True)
class Way:
    rule: str
    damp: float = 0.01
    damp_out: float = 1.0

    @classmethod
    def read(cls, words: str) -> Way:
        rule, *settings = words.split(",")
        held = dict(one.split("=", 1) for one in settings)
        if rule not in RULES or not held.keys() <= {"damp", "damp-out"}:
            raise ValueError(f"{words}: a way is one of {', '.join(RULES)}, then damp=NUMBER and damp-out=NUMBER, by commas")
        return cls(rule, float(held.get("damp", 0.01)), float(held.get("damp-out", 1.0)))

    def options(self) -> str:
        """As `make` takes them."""
        return f"--rule {self.rule}" + (f" --damp {self.damp:g}" if self.rule in ("one", "both") else "") + (f" --damp-out {self.damp_out:g}" if self.rule == "both" else "")


def taken(nats: dict[Way, float]) -> Way:
    """The way with the least cost; the usual one if nothing is clearly before it."""
    best = min(nats, key=lambda way: nats[way])
    return Way("both") if Way("both") in nats and nats[Way("both")] < (1 + LEVEL) * nats[best] else best


def run(o: argparse.Namespace) -> None:
    if len(devices := o.device.split(",")) > 1:
        return on_all(devices)
    begin, share = time.time(), Share.mine()
    source, device = Checkpoint(o.model), torch.device(o.device)
    told, others = (json.loads((folder / "prices.json").read_text()) for folder in (o.squares, o.other))
    if told["texts"] == others["texts"]:
        raise ValueError(f"both squares are of {told['texts']}: those of --other must come from texts the rounding never saw")
    chosen = choose(source, told, re.compile(ALONE), [o.form], None)
    layers = [int(one) for one in o.layers.split(",")] if o.layers else spread(1 + max(one["layer"] for one in told["matrices"] if one["layer"] is not None))
    if missing := [number for number in layers if not (o.other / f"layer-{number:03}.safetensors").exists()]:
        raise ValueError(f"{o.other} has no squares of the layers {missing}")
    ways = list(dict.fromkeys([Way("searched"), *map(Way.read, o.ways or USUAL)]))
    by = OnCard(o.program) if o.program else in_torch
    nats = torch.zeros(len(layers), len(ways), 2, device=device)  # by its own texts and by the others
    for item, number in enumerate(layers):
        if not share.takes(item):
            continue
        with spent("gauge", number, device):
            mine, theirs = (load_file(folder / f"layer-{number:03}.safetensors") for folder in (o.squares, o.other))
            for lot, members in lots([one for one in told["matrices"] if one["layer"] == number]).items():
                if lot not in chosen:
                    continue
                weights, scale = weights_of(source, members, o.form, device)
                for one, weight in zip(members, weights):
                    own, other = (squares_of(held, one, o.borrow, device) for held in (mine, theirs))
                    for way, row in zip(ways, nats[item]):
                        made = by_rule(way.rule, weight, own, FORMS[o.form], scale, way.damp, way.damp_out, by)
                        row += torch.tensor([own.nats(weight, made, told["places"]), other.nats(weight, made, others["places"])], device=device)
        print(f"{time.time() - begin:6.0f} s layer {number}", flush=True)
    share.meet(device)
    share.add_up(nats)
    share.part()
    if share.number:
        return
    sums = {way: (float(own), float(other)) for way, (own, other) in zip(ways, nats.sum(0).cpu())}
    base = sums[ways[0]][1]
    print(f"\n{'nats in layers ' + ','.join(map(str, layers)):44} {'its own texts':>14} {'other texts':>12} {'against searched':>17}")
    order = sorted(ways, key=lambda way: sums[way][1])
    for way in order:
        print(f"{way.options():44} {sums[way][0]:14.3e} {sums[way][1]:12.3e} {100 * (sums[way][1] / base - 1):+16.1f} %")
    take = taken({way: other for way, (_, other) in sums.items()})
    print(f"\nTake: make {take.options()}. Foretold against searched scales: {100 * (sums[take][1] / base - 1):+.1f} %"
          + (f"; no other way is foretold {100 * LEVEL:.0f} % closer than this usual one" if take == Way("both") else ""))
    if o.out:
        o.out.write_text(json.dumps({"take": take.options(), "layers": layers, "nats": {way.options(): nats[:, i].tolist() for i, way in enumerate(ways)}}, indent=1))


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("gauge", help="which rule and damping: a few layers, priced by other texts", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common(p)
    p.add_argument("ways", nargs="*", metavar="WAY")
    p.add_argument("--squares", type=Path, required=True, help="what the quant will be rounded by")
    p.add_argument("--other", type=Path, required=True, help="the squares of a few other texts")
    p.add_argument("--layers", help="by commas; the middles of four equal parts, if not given")
    p.add_argument("--form", default="nvfp4", choices=tuple(FORMS))
    p.add_argument("--borrow", type=float, default=256, help="as for make")
    p.add_argument("--program", type=Path, help="as for make")
    p.add_argument("--out", type=Path, help="a file for the result, which trials reads")
    p.set_defaults(run=run)
