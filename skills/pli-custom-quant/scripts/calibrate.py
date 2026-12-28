"""Public-text check, applied gate counts and held-out costs. Based on PLI Labs' DeepSeek Megaspeed Honeypot V-8 expert encoder."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from adapters import Layout, Network, Routes
from precision import Array, Unit, require

SAMPLE = Path(__file__).resolve().parents[1]/"templates"/"public.json"
SENSITIVE = re.compile(r"@|(?:/home/|/Users/|/mnt/|[A-Z]:\\)|\b(?:sk-|ghp_|github_pat_|Bearer\s)|"
                       r"\b(?:\d[ -]?){9,}\b|\b(?:confidential|privileged)\b", re.I)


@dataclass(frozen=True)
class Document:
    split: str
    kind: str
    source: str
    text: str


def read(path: Path, private: bool = False) -> list[Document]:
    entries = json.loads(path.read_text(encoding="utf8"))
    result: list[Document] = []
    seen, sources = set[str](), dict[str, str]()
    for i, item in enumerate(entries):
        require(isinstance(item, dict) and set(item) == {"split", "kind", "source", "text"}
                and all(isinstance(v, str) and v.strip() for v in item.values()), f"bad document {i}")
        d = Document(**item)
        require(d.split in ("fit", "judge", "test") and re.fullmatch("[a-z][a-z0-9_]*", d.kind),
                f"bad split or kind at {i}")
        if not private and SENSITIVE.search(" ".join(item.values())):
            raise ValueError(f"possible private material at document {i}, review locally")
        normalized = " ".join(d.text.casefold().split())
        source = " ".join(d.source.casefold().split())
        require(normalized not in seen and sources.setdefault(source, d.split) == d.split,
                f"duplicate text or source shared between splits at {i}")
        seen.add(normalized)
        result.append(d)
    fit, judge, test = ({x.kind for x in result if x.split == s} for s in ("fit", "judge", "test"))
    require(fit and fit == judge and fit <= test, "each fitted kind needs judge and test documents")
    return result


def shares(kinds: set[str], supplied: dict[str, float]) -> dict[str, float]:
    weights = supplied or dict.fromkeys(kinds, 1.)
    require(set(weights) == kinds and all(type(n) in (float, int) and np.isfinite(n) and n > 0
            for n in weights.values()), "give one positive weight per calibration kind")
    return {k: weights[k]/sum(weights.values()) for k in sorted(kinds)}


Rows = dict[str, Routes]


def capture(model: Network, docs: list[Document], split: str) -> dict[int, Rows]:
    require(split in ("fit", "judge"), "never use the final panel for fitting")
    batches: dict[tuple[int, str], list[Routes]] = {}
    for d in docs:
        if d.split != split:
            continue
        seen: set[int] = set()

        def save(layer: int, rows: Routes) -> None:
            require(layer not in seen, "a layer fired twice")
            rows.check(model.layout)
            seen.add(layer)
            batches.setdefault((layer, d.kind), []).append(rows)
        model.run(d.text, save)
        require(seen == set(range(model.layout.layers)), "missing capture")
    result: dict[int, Rows] = {}
    for (layer, kind), blocks in batches.items():
        result.setdefault(layer, {})[kind] = Routes(np.vstack([r.x for r in blocks]),
                                                   np.vstack([r.ids for r in blocks]),
                                                   np.vstack([r.weights for r in blocks]))
    return result


def counts(rows: Rows, expert: int) -> dict[str, dict[str, float]]:
    result = {}
    for k, r in rows.items():
        g = r.own(expert).astype(np.float64)
        result[k] = dict(rows=len(g), hits=int((r.ids == expert).sum()), weight=float(g.sum()),
                         weight2=float(g @ g))
    return result


def inputs(rows: Rows, expert: int, mix: dict[str, float], own: float) -> tuple[Array, Array]:
    """Mix layer background with routed rows. Route weights are squared once."""
    require(0 <= own <= 1 and rows.keys() == mix.keys(), "bad mixture")
    x = np.vstack([rows[k].x for k in mix])
    flat = np.concatenate([np.full(len(rows[k].x), mix[k]/len(rows[k].x), np.float32) for k in mix])
    routed = flat * np.concatenate([rows[k].own(expert) for k in mix])**2
    require(routed.sum() > 0, "INCONCLUSIVE expert had no positive fit routes")
    return x, np.asarray((1-own)*flat + own*routed/routed.sum(), np.float32)


def score(unit: Unit, other: Unit, rows: Rows, expert: int, mix: dict[str, float]) -> dict[str, float]:
    """Absolute contribution error per layer row, including zero for rows sent elsewhere."""
    require(rows.keys() == mix.keys(), "judge kinds differ")
    out: dict[str, float] = {}
    routed = 0
    for k, r in rows.items():
        g = r.own(expert)
        hit = g > 0
        routed += int(hit.sum())
        delta = other.forward(r.x[hit]).astype(np.float64) - unit.forward(r.x[hit])
        out[k] = float(np.square(delta*g[hit, None]).sum()/len(g))
    require(routed > 0 and all(np.isfinite(v) for v in out.values()),
            "INCONCLUSIVE expert has no usable judge rows")
    return out


def self_test() -> None:
    x = np.array([[1.], [2.]], np.float32)
    r = Routes(x, np.array([[0], [1]], np.int32), np.array([[.5], [1]], np.float32))
    r.check(Layout(1, 2, 1, 1, 1))
    rows = {"book": r}
    assert counts(rows, 0)["book"]["weight2"] == .25
    _, w = inputs(rows, 0, {"book": 1.}, .25)
    np.testing.assert_allclose(w, [.625, .375])
    assert score(Unit((x,)), Unit((x*0,)), rows, 0, {"book": 1.}) == {"book": .625}
    assert len(read(SAMPLE)) == 8
    print("calibration OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        documents = read(a.check)
        print(f"{len(documents)} documents. Pattern check only. Verify rights and review every source.")
