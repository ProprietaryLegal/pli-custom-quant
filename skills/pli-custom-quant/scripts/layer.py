"""Fit a captured unit offline, or convert layer captures for the DeepSeek Megaspeed Honeypot V-8 EXL3 encoder."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from adapters import DeepSeek41, Layout, Routes, digest
from calibrate import Rows, shares
from pack import candidate, choice, commit, json_bytes, sha, widths
from precision import Rounding, Unit, require


def load(path: Path, spec: Layout) -> Routes:
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == {"x", "ids", "weights"}, "expected x, ids, weights")
        rows = Routes(f["x"].astype(np.float32), f["ids"], f["weights"].astype(np.float32))
    rows.check(spec)
    return rows


def unit_file(path: Path, spec: Layout, limit: float) -> Unit:
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) == {"weight"}:
            require(spec.top == spec.experts == 1, "linear capture needs one route per row")
            unit = Unit((f["weight"].astype(np.float32),))
        else:
            require(set(f.files) == {"gate", "up", "down"}, "expected gate, up, down")
            unit = Unit(tuple(f[k].astype(np.float32) for k in ("gate", "up", "down")), limit)
    require(unit.matrices[0].shape == (spec.hidden, spec.width), "wrong unit shape")
    return unit


def convert(rows: Routes, path: Path) -> None:
    save = importlib.import_module("safetensors.numpy").save
    x = rows.x.astype(np.float16)
    require(np.isfinite(x).all(), "input out of half range")
    raw = save(dict(x=x, ids=rows.ids.astype(np.int32), weights=rows.weights))
    # Safetensors header order can differ. Compare decoded fields when resuming.
    if path.exists():
        read = importlib.import_module("safetensors.numpy").load
        a, b = read(path.read_bytes()), read(raw)
        require(a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k])
                for k in b), "different exported capture")
    else:
        commit(path, raw)


def fit_one(args: argparse.Namespace) -> None:
    mix = json.loads(args.shares)
    require(isinstance(mix, dict) and mix and all(re.fullmatch("[a-z][a-z0-9_]*", k) for k in mix),
            "name every kind")
    mix = shares(set(mix), mix)
    spec = Layout(*args.geometry)
    l, e = args.layer, args.expert
    require(0 <= l < spec.layers and 0 <= e < spec.experts, "unit out of range")
    data: dict[str, Rows] = {"fit": {}, "judge": {}}
    fingerprints: dict[str, str] = {}
    for split, panel in data.items():
        for k in mix:
            path = args.rows / f"L{l:02d}-{k}.{split}.npz"
            fp = digest(path)
            require(fp not in fingerprints.values(), "duplicated capture")
            fingerprints[path.name] = fp
            r = load(path, spec)
            panel[k] = r
            if args.exl_rows:
                convert(r, args.exl_rows / path.with_suffix(".safetensors").name)
    if args.only_export:
        require(args.exl_rows, "--only-export requires --exl-rows")
        return
    if args.deepseek:
        require(spec == DeepSeek41.layout, "expected original DeepSeek V4.1 geometry")
        unit = DeepSeek41(args.deepseek).get(l, e)
    else:
        require(args.unit, "provide --unit or --deepseek")
        unit = unit_file(args.unit, spec, args.clip)
    settings: dict[str, Any] = dict(captures=fingerprints, mix=mix, layout=vars(spec),
                                    source=[sha(w.tobytes()) for w in unit.matrices],
                                    clip=str(unit.limit), own=args.own, damping=args.damping, rounding=args.rounding,
                                    code={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")})
    run_id = sha(json_bytes(settings))
    commit(args.out / f"L{l:04d}-E{e:04d}.run.json", json_bytes(settings))
    for bits in args.bits:
        record = candidate(args.out, unit, data["fit"], data["judge"], mix, l, e,
                           bits, args.own, args.damping, run_id, Rounding(args.rounding))
        print(json.dumps(vars(choice(record, mix)), allow_nan=False))


def main() -> None:
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, nargs="?")
    p.add_argument("out", type=Path, nargs="?")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--unit", type=Path)
    src.add_argument("--deepseek", type=Path)
    src.add_argument("--only-export", action="store_true")
    p.add_argument("--geometry", nargs=5, type=int, metavar=("LAYERS", "EXPERTS", "TOP", "WIDTH", "HIDDEN"))
    p.add_argument("--layer", type=int)
    p.add_argument("--expert", type=int, default=0)
    p.add_argument("--shares", help="JSON object of positive kind weights")
    p.add_argument("--bits", type=widths, default="3,4,8")
    p.add_argument("--own", type=float, default=.25)
    p.add_argument("--clip", type=float, default=np.inf)
    p.add_argument("--rounding", choices=[r.value for r in Rounding], default="learned")
    p.add_argument("--damping", type=float, default=.3)
    p.add_argument("--exl-rows", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            f = Path(directory)/"projection.npz"
            np.savez(f, weight=np.array([[2., -1.]]))
            unit = unit_file(f, Layout(1, 1, 1, 2, 1), np.inf)
            np.testing.assert_array_equal(unit.forward(np.array([[3., 4.]], np.float32)), [[2.]])
        print("layer OK")
    elif None in (args.rows, args.out, args.layer, args.shares, args.geometry):
        p.error("need rows, out, --geometry, --layer and --shares")
    else:
        fit_one(args)


if __name__ == "__main__":
    main()
