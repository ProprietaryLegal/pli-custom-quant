# SPDX-License-Identifier: Apache-2.0
"""A list of trials on the first layers of the very model, before the long run: does every step go through, and what will the whole take?

    rehearse PLAN.json --out NEW            the plan of `trials`, with all its options and every quant in it
    rehearse PLAN.json --out NEW --at NAME  where several machines share the work: each of them, with the same --out

The model is cut after so many layers that every kind of layer has come up, three at least: the same files, a shorter config.json. The table of words and the head, often the
largest matrices, stay in. Everything runs once with a few texts and, where texts count, once with a fifth of them. From these two follow the time of all layers and all texts,
the memory and the disk. The times are ESTIMATES: files that come from a drive for the first time, and other programs on the machine, make them longer.

A step that fails here would have failed in the long run too, after hours. What only later layers do, a rehearsal does not see.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from judge import LEARNT
from prices import fed, spread
from texts import in_turn
from trials import GAUGED, Dead, Desk, Ended, Failed, Place, Plan, do, place_of, steps_of, work
from walk import BESIDE, Checkpoint, Walk


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ cutting


@dataclass(frozen=True)
class Cut:
    kinds: list[int]  # the kind of every layer of the whole model
    layers: int  # how many of them are left

    @property
    def all_seen(self) -> bool:
        return set(self.kinds[: self.layers]) == set(self.kinds)


def cut_model(model: Path, out: Path, least: int, most: int) -> Cut:
    """`out` becomes a model of its own that is the first layers of `model`."""
    source = Checkpoint(model)
    walk = Walk(model, source, empty=True)
    raw = json.loads((model / "config.json").read_text())
    text = next((raw[key] for key in ("text_config", "llm_config", "language_config") if "num_hidden_layers" in raw.get(key, {})), raw)
    depth = len(walk.layers)
    lists = {key: value for key, value in text.items() if isinstance(value, list) and len(value) == depth}
    seen: dict[tuple[Any, ...], int] = {}
    kinds = []
    for number in range(depth):
        names = tuple(sorted((name.replace(f".{number}.", ".#.", 1), *map(str, source.form(name))) for name in walk.where[number]))
        kinds.append(seen.setdefault((names, *(json.dumps(value[number]) for value in lists.values())), len(seen)))
    needed = 1 + max(kinds.index(kind) for kind in seen.values())
    layers = min(depth, max(least, min(needed, most)))
    gone = {name for number in range(layers, depth) for name in walk.where[number]}
    places = {name: file for name, file in source.places.items() if name not in gone and f"{BESIDE.sub('', name)}.weight" not in gone and name.removesuffix("_packed") not in gone}
    out.mkdir(parents=True)
    for file in sorted(set(places.values())):
        (out / file).symlink_to((model / file).resolve())
    (out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": places}))
    text.update({"num_hidden_layers": layers} | {key: value[:layers] for key, value in lists.items()})
    (out / "config.json").write_text(json.dumps(raw, indent=1))
    for path in model.iterdir():
        if path.is_file() and path.suffix in (".json", ".txt", ".jinja", ".model") and not (out / path.name).exists():
            shutil.copyfile(path, out / path.name)
    return Cut(kinds, layers)


def few_texts(path: Path, count: int, out: Path) -> int:
    """`count` texts of a set, every kind in turn, or all if there are no more. How many it has become."""
    held, about = load_file(path), json.loads(path.with_suffix(".json").read_text())
    kinds = about["kinds"]
    turn = in_turn(kinds, count)
    save_file({key: value[turn].contiguous() for key, value in held.items()}, out)
    out.with_suffix(".json").write_text(json.dumps(about | {"kinds": [kinds[i] for i in turn], "from": []}))
    return len(turn)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- foretelling


@dataclass(frozen=True)
class Took:
    """What a step took with so many texts, seconds inside layers by what was done and in which layer."""

    texts: int
    seconds: float
    layers: dict[tuple[str, int], float]
    card: int
    memory: int
    processes: int = 1


def straight(few: float, a: float, more: float, b: float, at: float) -> float:
    """The line through two points, at a third; what grows with the texts cannot shrink with them."""
    slope = max(0.0, (b - a) / (more - few)) if more > few else 0.0
    return max(0.0, max(a, b) - slope * (more - at)) if slope else max(a, b)


def whole(few: Took, more: Took, texts: int, kinds: list[int], side_by_side: int = 1, visited: list[int] | None = None) -> float:
    """Seconds with all layers, or those `visited`, and all texts. A layer costs a time of its own and one for each text; so does what lies outside the layers. What the first layer
    took beyond the middle one of its kind, because everything was used for the first time, comes once."""
    def of(took: Took, what: str, kind: int) -> float:
        some = [seconds for (did, number), seconds in took.layers.items() if did == what and kinds[number] == kind] or [seconds for (did, _), seconds in took.layers.items() if did == what]
        return median(some)

    did = sorted({what for what, _ in more.layers})
    inside = sum(straight(few.texts, of(few, what, kinds[number]), more.texts, of(more, what, kinds[number]), texts) for what in did for number in visited or range(len(kinds)))
    rest = [took.seconds - sum(of(took, what, kinds[number]) for what, number in took.layers) / side_by_side for took in (few, more)]
    return straight(few.texts, rest[0], more.texts, rest[1], texts) + inside / side_by_side


def sets(depth: int, every: int) -> int:
    """How many times prices holds what a layer reads, at most: one in `every` layers, the layers walked again, what the last gave and what is sent back."""
    return math.ceil(depth / every) + min(every, depth) + 1


def by_kind(sizes: dict[int, int], cut: Cut, visited: list[int] | None = None) -> int:
    """Bytes of all layers, or those `visited`, from the bytes of the first."""
    mean = {kind: [size for number, size in sizes.items() if cut.kinds[number] == kind] for kind in set(cut.kinds)}
    every = [size for size in sizes.values()]
    return round(sum(sum(mean[kind] or every) / len(mean[kind] or every) for kind in (cut.kinds[number] for number in visited or range(len(cut.kinds)))))


def span(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def gib(size: float) -> str:
    return f"{size / 2**30:.1f} GiB"


def free_memory() -> int:
    told = Path("/proc/meminfo")
    if told.exists():
        return 1024 * next(int(line.split()[1]) for line in told.read_text().splitlines() if line.startswith("MemAvailable:"))
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- the whole


def took(desk: Desk, step: str, texts: int) -> Took | None:
    state = desk.state(step)
    if not isinstance(state, Ended):
        return None
    shares = [json.loads(path.read_text()) for path in sorted(desk.folder.glob(desk.file(step).stem + ".told*"))]
    layers: dict[tuple[str, int], list[float]] = {}
    for share in shares:
        for what, number, seconds in share["layers"]:
            if number is not None:
                layers.setdefault((what, number), []).append(seconds)
    return Took(texts, state.seconds, {key: sum(some) / len(some) for key, some in layers.items()}, max(share["card"] for share in shares), sum(share["memory"] for share in shares), len(shares))


def option(words: list[str], name: str, default: str) -> str:
    return next((words[i + 1] for i in range(len(words) - 2, -1, -1) if words[i] == name), default)


def run(o: argparse.Namespace) -> None:
    plan = Plan.read(o.plan)
    place = place_of(plan, o.at)
    mine = o.out / place.name
    cut = cut_model(place.model, mine / "model", o.layers, o.most)
    kinds = len(set(cut.kinds))
    print(f"{cut.layers} of {len(cut.kinds)} layers, {kinds} kind{'s' * (kinds > 1)} of them" + ("" if cut.all_seen else f"; NOT ALL KINDS: --most {len(cut.kinds)} would take them in"), flush=True)
    processes = max(len(option(place.words(kind), "--device", "cpu").split(",")) for kind in ("prices", "make"))
    few = max(int(option(place.words(kind), "--rows", "2")) for kind in ("prices", "judge")) * processes
    sources = {"fit": place.fit, "test": place.test} | ({"aside": place.aside} if place.aside else {})
    every = {which: len(json.loads(path.with_suffix(".json").read_text())["kinds"]) for which, path in sources.items()}
    counts, desks, well = {"few": dict.fromkeys(every, few), "more": {which: max(3 * few, math.ceil(count / 5)) for which, count in every.items()}}, {}, True
    for name, count in counts.items():
        for which, path in sources.items():
            count[which] = few_texts(path, count[which], mine / f"{name}-{which}.safetensors")
        quants: list[dict[str, str]] = [{"name": "plain", "folder": "../few/quants/plain"}] + [{"name": one.name, "make": GAUGED} for one in plan.quants if one.gauged]
        if name == "few":
            quants = [{"name": one.name, "against": one.against} | ({"folder": str(one.source)} if isinstance(one.source, Path) else {"make": one.source, "prices": one.prices}) for one in plan.quants]
        own = {"does": place.does, "options": {kind: shlex.join(words) for kind, words in place.options.items()}} | ({"copy": str(place.copy / "rehearsal")} if place.copy else {})
        small = mine / f"{name}.json"
        texts = {which: f"{name}-{which}.safetensors" for which in sources}
        small.write_text(json.dumps({"model": "model", "work": f"../{name}", "quants": quants, "places": {place.name: own}} | texts, indent=1))
        shorter = Plan.read(small)
        here = shorter.places[0]
        desks[name] = Desk(here.work)
        if name == "few":
            well = work(shorter, here)
        else:  # only what takes longer with more texts
            again = [step for step in steps_of(shorter) if step.name in ("prices", "aside", "original", "judge plain") and step.kind in place.does]
            well = all(desks[name].take(step, here) and do(step, here, desks[name]) for step in again)
        if not well:
            break
    raise SystemExit(tell(plan, place, cut, every, counts, desks, well, o.out))


def tell(plan: Plan, place: Place, cut: Cut, texts: dict[str, int], counts: dict[str, dict[str, int]], desks: dict[str, Desk], well: bool, out: Path) -> int:
    """The screen a person reads. 1 if a step failed."""
    tokens = {kind: load_file(path)["tokens"].numel() for kind, path in (("fit", place.fit), ("test", place.test), ("aside", place.aside)) if path}
    config = Walk(out / place.name / "model", Checkpoint(out / place.name / "model"), empty=True).model.config.get_text_config()
    one_set = {kind: 4 * count * int(config.hidden_size) for kind, count in tokens.items()}
    for count in (texts, *counts.values()):  # the judge reads some of the texts learnt from as well
        count["judged"] = count["test"] + (min(LEARNT, count["fit"]) if place.learnt() else 0)
    one_set["judged"] = one_set["test"] + one_set["fit"] * (texts["judged"] - texts["test"]) // texts["fit"]
    every = int(option(place.words("prices"), "--every", "1"))
    small = desks["few"].work

    def files(folder: Path, visited: list[int] | None = None) -> int:
        """Bytes of a folder of layers, if all layers, or those `visited`, were there."""
        sizes = {number: path.stat().st_size for number in range(cut.layers) if (path := folder / f"layer-{number:03}.safetensors").exists()}
        return by_kind(sizes, cut, visited) + ((folder / "outside.safetensors").stat().st_size if (folder / "outside.safetensors").exists() else 0) if sizes else 0

    rows: list[tuple[str, float, int, int, int]] = []  # step, seconds, card, memory, disk
    for step in steps_of(plan):
        if step.kind not in place.does:
            continue
        kind = "aside" if step.name == "aside" else "fit" if step.kind == "prices" else "test" if step.name == "trial" else "judged"
        a = took(desks["few"], step.name, counts["few"][kind])
        if a is None:
            break
        twin = step.name if step.name in ("original", "trial", "aside") else {"judge": "judge plain", "prices": "prices"}.get(step.kind, step.name)
        b = took(desks["more"], twin, counts["more"][kind]) if "more" in desks and step.kind != "make" else None
        first = took(desks["few"], twin, counts["few"][kind]) if b else None
        side = len(option(place.words("make"), "--device", "cpu").split(",")) if step.kind == "make" else 1
        gauged = spread(len(cut.kinds)) if step.name in ("aside", "gauge") else None
        seconds = whole(first or a, b or a, texts[kind], cut.kinds, side, gauged if step.name == "gauge" else None)
        held = {"prices": lambda depth: sets(depth, every), "make": lambda depth: 0, "judge": lambda depth: 3}[step.kind]
        base = a.memory - held(cut.layers) * one_set[kind] * counts["few"][kind] // texts[kind]
        memory = max(a.memory, base + held(len(cut.kinds)) * one_set[kind])
        made = small / Path(option(step.words(place), "--out", "")).name if step.kind == "prices" else small / "quants" / step.quant.name if step.kind == "make" and step.quant else None
        disk = files(made, gauged) if made else one_set["judged"] if step.name == "original" else 0
        rows.append((step.name, seconds, max(a.card, b.card if b else 0), memory, disk))

    print(f"\nWHAT THE WHOLE TAKES, an ESTIMATE from {cut.layers} of {len(cut.kinds)} layers; {counts['few']['fit']} and {counts['more']['fit']} of {texts['fit']} texts to fit, "
          f"{counts['few']['test']} and {counts['more']['test']} of {texts['test']} to judge")
    print(f"{'step':24} {'time':>9} {'card':>10} {'memory':>10} {'disk':>10}")
    for name, seconds, card, memory, disk in rows:
        print(f"{name:24} {span(seconds):>9} {gib(card) if card else '':>10} {gib(memory):>10} {f'{disk / 1e9:.1f} GB' if disk else '':>10}")
    total, most, disk = sum(row[1] for row in rows), max((row[3] for row in rows), default=0), sum(row[4] for row in rows)
    free, room = free_memory(), shutil.disk_usage(out).free
    print(f"{'together':24} {span(total):>9} {'':10} {gib(most):>10} {disk / 1e9:7.1f} GB   This machine has {gib(free)} of memory free, and {room / 1e9:.0f} GB on this disk.")
    cards = {device for kind in place.does for device in option(place.words(kind), "--device", "cpu").split(",") if device != "cpu"}
    taken = {device: total - left for device in sorted(cards) for left, total in [torch.cuda.mem_get_info(device)] if total - left > 2**30}
    if taken:
        print("Others hold " + ", ".join(f"{gib(size)} of {device}" for device, size in taken.items()) + ": when they compute, a step can take several times as long, here as in the long run.")
    if disk > room:
        print(f"NOT ENOUGH DISK: {(disk - room) / 1e9:.0f} GB are missing.")
    if most > 0.9 * free and rows and rows[0][0] == "prices":
        base = rows[0][3] - sets(len(cut.kinds), every) * one_set["fit"]
        fits = next((e for e in range(1, len(cut.kinds) + 1) if base + sets(len(cut.kinds), e) * one_set["fit"] < 0.9 * free), None)
        print("NOT ENOUGH MEMORY for prices: " + (f"--every {fits} needs {gib(base + sets(len(cut.kinds), fits) * one_set['fit'])} and walks forward a second time." if fits else "take fewer texts at a time."))
    if (priced := small / "squares" / "prices.json").exists():
        print(fed(json.loads(priced.read_text()), texts["fit"] / counts["few"]["fit"]))
    odd = [one.name for one in plan.quants if not isinstance(one.source, Path) and one.name != "spoiled" and worse(small / "quants" / one.name)]
    for name in odd:
        print(f"LOOK AT {name}: by its own squares it costs more than searched scales do, which this way of rounding should never.")
    if well:
        print("Every step went through.")
        return 0
    for step in steps_of(plan):
        for desk in desks.values():
            state = desk.state(step.name)
            if isinstance(state, (Failed, Dead)):
                print(f"STOPPED at {step.name}: {state.said}\nThe whole run would have come this far after about {span(total)}. Its log: {desk.log(step.name)}")
    return 1


def worse(folder: Path) -> bool:
    """A rule that passes errors on, and yet costs more than the search it starts from."""
    path = folder / "made.json"
    if not path.exists():
        return False
    told = json.loads(path.read_text())
    if told["options"]["rule"] not in ("one", "both"):
        return False
    each = {one["with"]: one for one in told["matrices"].values() if "searched" in one}
    return sum(one["made"] for one in each.values()) > sum(one["searched"] for one in each.values())


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("rehearse", help="the first layers through every step, and what the whole will take", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path)
    p.add_argument("--out", type=Path, required=True, help="a new folder; it may go when you have read the result")
    p.add_argument("--at", help="which of the plan's places this is")
    p.add_argument("--layers", type=int, default=3, help="at least so many")
    p.add_argument("--most", type=int, default=8, help="and no more than so many, though a kind of layer were missing")
    p.set_defaults(run=run)
