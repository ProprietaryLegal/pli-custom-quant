# SPDX-License-Identifier: Apache-2.0
"""What have others made of this model? Before any work of your own.

    others list ORG/MODEL                     its quants on Hugging Face: form, size, licence, use
    others same ORG/MODEL ORG/QUANT           did they retrain it? holds the small weights that nobody rounds (norms, biases) against the original's, byte by byte

A retrained quant is a model of its own: never put its matrices beside the original's norms, or the other way round. Only the names of public models go over the network.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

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


def small(files: Files, most: int = 1 << 20) -> dict[str, Place]:
    """Weights in plain floating point with one side, by name: type, shape, file, and where they lie in it."""
    out: dict[str, Place] = {}
    for name in files.names():
        (size,) = struct.unpack("<Q", files.part(name, 0, 8))
        for key, held in json.loads(files.part(name, 8, 8 + size)).items():
            if key != "__metadata__" and len(held["shape"]) == 1 and held["dtype"] in ("BF16", "F16", "F32") and held["data_offsets"][1] - held["data_offsets"][0] <= most:
                if not re.search(r"(_scale|scale_2|zero_point)$", key):
                    start, stop = held["data_offsets"]
                    out[key] = (held["dtype"], held["shape"], name, 8 + size + start, 8 + size + stop)
    return out


def same(original: Files, quant: Files, most: int = 48) -> tuple[int, int, int]:
    """How many of the small weights both have alike, how many were held against each other, how many there are. Evenly through the model if there are more than `most`."""
    ours, theirs = small(original), small(quant)
    both = [name for name in ours if name in theirs and ours[name][:2] == theirs[name][:2]]
    some = both[:: max(1, -(-len(both) // most))]
    alike = sum(original.part(*ours[name][2:]) == quant.part(*theirs[name][2:]) for name in some)
    return alike, len(some), len(both)


def run_list(o: argparse.Namespace) -> None:
    found = json.loads(get(f"{HUB}/api/models?filter=base_model:quantized:{o.model}&sort=downloads&direction=-1&limit=1000&full=true"))
    if not found:
        print(f"No quant names {o.model} as its base. Quants that do not say so are not found here: search by name as well.")
        return
    forms: Counter[str] = Counter()
    for one in found:
        words = f"{one['id']} {' '.join(one.get('tags', []))}".lower()
        one["forms"] = [form for form in FORMS if form in words] or ["?"]
        forms.update(one["forms"][:1])
    print(f"{len(found)}{' or more' if len(found) == 1000 else ''} quants of {o.model}, by form: {', '.join(f'{form} {n}' for form, n in forms.most_common())}\n")
    shown = [one for one in found if not o.form or o.form in one["forms"]][: o.most]
    for one in shown:
        licence = next((tag.removeprefix("license:") for tag in one.get("tags", []) if tag.startswith("license:")), "no licence named")
        print(f"{one.get('downloads', 0):>9} a month  {one.get('lastModified', '')[:10]}  {'/'.join(one['forms'][:2]):16} {licence:14} {HUB}/{one['id']}")


def run_same(o: argparse.Namespace) -> None:
    original, quant = (Folder(Path(place)) if Path(place).is_dir() else Hub.newest(place) for place in (o.original, o.quant))
    alike, looked, there = same(original, quant)
    if not looked:
        print("INCONCLUSIVE: the two have no small weights of the same name, type and shape")
        raise SystemExit(3)
    told = "rounded from the original" if alike == looked else "RETRAINED or changed: its matrices and the original's norms do not belong together"
    print(f"{alike} of {looked} small weights are the original's, byte by byte ({there} in both): {told}")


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
