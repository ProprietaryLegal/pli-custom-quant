# SPDX-License-Identifier: Apache-2.0
"""What have others made of this model? Before any work of your own.

    others list ORG/MODEL                     its quants on Hugging Face: form, last change, licence, use; those that name it as their base and those that only bear its name
    others same ORG/MODEL ORG/QUANT           did they retrain it, and by which rule did they round it? A few megabytes of both are read, not the whole

Retrained: the small weights that nobody rounds (norms, biases) are not the original's, byte by byte. Such a quant is a model of its own: never put its matrices beside the
original's norms, or the other way round. The rule: of four of its NVFP4 matrices, how many codes and scales are those that plain rounding gives. Nearly all: one such quant
stands for all of them. Only the names of public models go over the network.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from fourbit import NVFP4, Blocks, searched
from walk import Checkpoint, plain_names

HUB = "https://huggingface.co"
FORMS = ("nvfp4", "mxfp4", "fp8", "gguf", "awq", "gptq", "exl3", "exl2", "mlx", "int4", "int8", "4-bit", "8-bit", "compressed-tensors", "bitsandbytes")


def get(url: str, start: int | None = None, stop: int | None = None) -> bytes:
    headers = {"User-Agent": "requant"} | ({"Range": f"bytes={start}-{stop - 1}"} if start is not None and stop is not None else {})
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as answer:
        if "Range" in headers and answer.status != 206:
            raise ValueError(f"{url} does not serve parts of a file")
        return bytes(answer.read())


class Files(Protocol):
    def names(self) -> list[str]: ...
    def part(self, name: str, start: int, stop: int) -> bytes: ...


@dataclass(frozen=True)
class Folder:
    path: Path

    def names(self) -> list[str]:
        return [p.name for p in self.path.glob("*.safetensors")]

    def part(self, name: str, start: int, stop: int) -> bytes:
        with (self.path / name).open("rb") as file:
            file.seek(start)
            return file.read(stop - start)


@dataclass(frozen=True)
class Hub:
    model: str
    revision: str

    @classmethod
    def newest(cls, model: str) -> Hub:
        return cls(model, json.loads(get(f"{HUB}/api/models/{model}"))["sha"])

    def names(self) -> list[str]:
        return [one["rfilename"] for one in json.loads(get(f"{HUB}/api/models/{self.model}/revision/{self.revision}"))["siblings"] if re.fullmatch(r"[^/]*\.safetensors", one["rfilename"])]

    def part(self, name: str, start: int, stop: int) -> bytes:
        return get(f"{HUB}/{self.model}/resolve/{self.revision}/{name}", start, stop)


Place = tuple[str, list[int], str, int, int]
TYPES = {"BF16": torch.bfloat16, "F16": torch.half, "F32": torch.float, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8, "I8": torch.int8, "I32": torch.int32, "I64": torch.int64}


class Far(Checkpoint):
    """A checkpoint of which only the parts asked for are read. `at`: of every tensor its type, shape, file, and where it lies in it."""

    def __init__(self, files: Files):
        self.source, self.at = files, dict[str, Place]()
        for file in files.names():
            (size,) = struct.unpack("<Q", files.part(file, 0, 8))
            for name, held in json.loads(files.part(file, 8, 8 + size)).items():
                if name != "__metadata__":
                    start, stop = held["data_offsets"]
                    self.at[name] = (held["dtype"], held["shape"], file, 8 + size + start, 8 + size + stop)
        for name, (kind, shape, file, start, stop) in list(self.at.items()):  # a bank of experts in one piece: published quants have each expert for itself
            if len(shape) == 3 and (bank := re.fullmatch(r"(.*\.experts)\.(\w+)", name)):
                size = (stop - start) // shape[0]
                self.at |= {f"{bank[1]}.{i}.{bank[2]}.weight": (kind, shape[1:], file, start + i * size, start + (i + 1) * size) for i in range(shape[0])}
        self.places, self.names = {name: place[2] for name, place in self.at.items()}, plain_names(self.at)

    def form(self, name: str) -> tuple[str, list[int]]:
        return self.at[name][:2]

    def bytes_of(self, name: str) -> bytes:
        return self.source.part(*self.at[name][2:])

    def raw(self, name: str) -> Tensor:
        kind, shape = self.form(name)
        return torch.frombuffer(bytearray(self.bytes_of(name)), dtype=TYPES[kind]).view(shape)


def evenly(names: list[str], most: int) -> list[str]:
    return names[:: max(1, -(-len(names) // most))]


def same(original: Far, quant: Far, most: int = 48) -> tuple[int, int, int]:
    """Of the small weights, those with one side: how many both have alike, how many were held against each other, how many there are. Evenly through the model if they are many."""
    small = lambda name: name in quant.at and len(original.form(name)[1]) == 1 and original.form(name)[0] in ("BF16", "F16", "F32") and original.form(name) == quant.form(name)
    both = [name for name in original.names if name in original.at and small(name)]
    some = evenly(both, most)
    with ThreadPoolExecutor(8) as pool:
        alike = sum(pool.map(lambda name: original.bytes_of(name) == quant.bytes_of(name), some))
    return alike, len(some), len(both)


def like_plain(original: Far, quant: Far, count: int = 4) -> tuple[float, float] | None:
    """The share of codes and of scales that the makers' plain rule gives as well, with the quant's own matrix scales. Of the smallest NVFP4 matrices, evenly through the model."""
    fours = [name for name in quant.names if any(name + end in quant.at for end in ("_scale_2", "_global_scale"))]
    if not fours:
        return None
    if not (fours := [name for name in fours if name in original.at]):
        print("INCONCLUSIVE, by which rule: none of its NVFP4 matrices has a name that the original knows")
        raise SystemExit(3)
    size = lambda name: torch.Size(original.form(name)[1]).numel()
    least, codes, scales = min(map(size, fours)), [], []
    for name in evenly([name for name in fours if size(name) == least], count):
        made = quant.rounded(name)
        if not isinstance(made, Blocks) or made.form is not NVFP4:
            raise ValueError(f"{name} is no NVFP4")
        plain = searched(original.tensor(name), scale=made.matrix_scale, plain=True)
        codes.append(float((made.codes == plain.codes).float().mean()))
        scales.append(float((made.scales == plain.scales).float().mean()))
    return sum(codes) / len(codes), sum(scales) / len(scales)


def run_list(o: argparse.Namespace) -> None:
    ask = lambda what: json.loads(get(f"{HUB}/api/models?{what}&sort=downloads&direction=-1&limit=1000&full=true"))
    found = ask(f"filter=base_model:quantized:{o.model}")
    named = {one["id"] for one in found} | {o.model}
    by_name = [one for one in ask("search=" + urllib.parse.quote(f"{o.model.partition('/')[2]} {o.form or ''}".strip())) if one["id"] not in named]
    forms: Counter[str] = Counter()
    for one in found + by_name:
        words = f"{one['id']} {' '.join(one.get('tags', []))}".lower()
        one["forms"] = [form for form in FORMS if form in words] or ["?"]
    by_name = [one for one in by_name if one["forms"] != ["?"]]
    forms.update(one["forms"][0] for one in found)
    print(f"{len(found)}{' or more' if len(found) == 1000 else ''} quants name {o.model} as their base, by form: {', '.join(f'{form} {n}' for form, n in forms.most_common()) or 'none'}. "
          f"{len(by_name)} more only bear its name\n")
    shown = sorted((one for one in found + by_name if not o.form or o.form in one["forms"]), key=lambda one: -one.get("downloads", 0))[: o.most]
    for one in shown:
        licence = next((tag.removeprefix("license:") for tag in one.get("tags", []) if tag.startswith("license:")), "no licence named")
        beside = "" if one["id"] in named else "  (by its name only)"
        print(f"{one.get('downloads', 0):>9} a month  {one.get('lastModified', '')[:10]}  {'/'.join(one['forms'][:2]):16} {licence:14} {HUB}/{one['id']}{beside}")


def run_same(o: argparse.Namespace) -> None:
    original, quant = (Far(Folder(Path(place)) if Path(place).is_dir() else Hub.newest(place)) for place in (o.original, o.quant))
    alike, looked, there = same(original, quant)
    if not looked:
        print("INCONCLUSIVE: the two have no small weights of the same name, type and shape")
        raise SystemExit(3)
    told = "rounded from the original" if alike == looked else "RETRAINED or changed: its matrices and the original's norms do not belong together"
    print(f"{alike} of {looked} small weights are the original's, byte by byte ({there} in both): {told}")
    if alike == looked and (like := like_plain(original, quant)):
        told = "the makers' plain rule" if min(like) > 0.9 else "scales searched, errors passed on, or both: judge it"
        print(f"{100 * like[0]:.0f} % of its codes and {100 * like[1]:.0f} % of its scales are those of plain rounding: {told}")


def add(sub: Any) -> None:
    p = sub.add_parser("others", help="what have others made of this model?", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_subparsers(dest="what", required=True)
    a = what.add_parser("list")
    a.add_argument("model")
    a.add_argument("--form", choices=FORMS)
    a.add_argument("--most", type=int, default=25)
    a.set_defaults(run=run_list)
    b = what.add_parser("same")
    b.add_argument("original", help="a model on the hub, or a local folder")
    b.add_argument("quant")
    b.set_defaults(run=run_same)
