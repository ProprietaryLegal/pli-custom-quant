"""Verified records, adapting PLI Labs' one-record-per-expert encoder and manifest-last writer."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from adapters import Layout, Mixtral, Network, digest
from allocate import Choice
from calibrate import Rows, counts, inputs, score
from precision import Rounding, Unit, require, size

Record = dict[str, Any]
CODEC = "pli-group32-v1"


def json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def commit(path: Path, raw: bytes) -> None:
    """Publish a complete file once, even with competing workers on shared storage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(digest(path) == sha(raw), f"checksum conflict at {path.name}. Use a new run folder")
    finally:
        tmp.unlink()


def label(layer: int, expert: int) -> str:
    return f"L{layer:04d}-E{expert:04d}"


def widths(values: str) -> list[int]:
    bits = [int(v) for v in values.split(",")]
    require(bits and len(set(bits)) == len(bits) and all(2 <= b <= 9 or b == 32 for b in bits),
            "expected distinct widths, 2 through 9 or 32")
    return sorted(bits)


def restore(source: Unit, raw: bytes, bits: int) -> Unit:
    if bits == 32:
        require(raw == b"".join(w.astype("<f4").tobytes() for w in source.matrices), "original differs")
        return source
    return source.read(raw, bits)


def check_record(folder: Path, item: Record, name: str) -> Path:
    bits = item["bits"]
    require(type(bits) is int and (bits == 32 or 2 <= bits <= 9)
            and item["unit"] == name and item["file"] == f"{name}-{bits}.bin", "record identity")
    path = folder/f"{name}-{bits}.bin"
    require(path.is_file() and not path.is_symlink() and digest(path) == item["sha256"],
            f"checksum mismatch or missing file {path.name}")
    shapes = item["shapes"]
    require(len(shapes) in (1, 3) and all(len(s) == 2 and all(type(n) is int and n > 0 for n in s)
            for s in shapes), "invalid shapes")
    expected = sum(a*b*4 if bits == 32 else size((a, b), bits) for a, b in shapes)
    require(item["bytes"] == path.stat().st_size == expected, "record size")
    return path


def candidate(folder: Path, unit: Unit, fit: Rows, judge: Rows, mix: dict[str, float], layer: int,
              expert: int, bits: int, own: float, damping: float, run_id: str, rounding: Rounding) -> Record:
    name = label(layer, expert)
    path = folder/f"{name}-{bits}.bin"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        record: Record = json.loads(receipt.read_text())
        require(record["run"] == run_id and record["bits"] == bits and
                record["shapes"] == [list(m.shape) for m in unit.matrices], "stale record")
        check_record(folder, record, name)
        require(sha(json_bytes(record["loss"])) == record["loss_hash"], "damaged score")
        return record
    if bits == 32:
        raw = b"".join(w.astype("<f4").tobytes() for w in unit.matrices)
    else:
        x, weight = inputs(fit, expert, mix, own)
        raw = unit.fit(x, weight, bits, damping, rounding)
    commit(path, raw)
    require(digest(path) == sha(raw), "write checksum")
    decoded = restore(unit, path.read_bytes(), bits)
    loss = score(unit, decoded, judge, expert, mix)
    record = dict(unit=name, run=run_id, file=path.name, bytes=len(raw), sha256=sha(raw), bits=bits,
                  shapes=[list(m.shape) for m in unit.matrices], fit=counts(fit, expert),
                  judge=counts(judge, expert), loss=loss, loss_hash=sha(json_bytes(loss)))
    commit(receipt, json_bytes(record))
    return record


def choice(item: Record, mix: dict[str, float]) -> Choice:
    return Choice(item["unit"], str(item["bits"]), (item["bytes"],),
                  sum(v*item["loss"][k] for k, v in mix.items()))


def assemble(root: Path, model: Network, selected: list[Choice], run_id: str, limit: int) -> None:
    records = []
    for c in sorted(selected, key=lambda x: x.unit):
        src = root/"candidates"
        item = json.loads((src/f"{c.unit}-{c.form}.json").read_text())
        require(item["run"] == run_id and str(item["bits"]) == c.form, "wrong job")
        source = check_record(src, item, c.unit)
        commit(root/"pack"/item["file"], source.read_bytes())
        records.append({k: item[k] for k in ("unit", "file", "sha256", "bytes", "bits", "shapes")})
    total = model.fixed + sum(r["bytes"] for r in records)
    require(total <= limit and len(records) == len(model.layout.keys()), "incomplete or oversized pack")
    manifest = dict(codec=CODEC, base=model.identity, layout=vars(model.layout), records=records,
                    fixed_bytes=model.fixed, weight_bytes=total, limit=limit)
    raw = json_bytes(manifest)
    commit(root/"pack"/"manifest.json", raw)
    commit(root/"pack"/"manifest.sha256", (sha(raw)+"\n").encode())


def verify(folder: Path, model: Network | None = None) -> Record:
    raw = (folder/"manifest.json").read_bytes()
    require(sha(raw) == (folder/"manifest.sha256").read_text().strip(), "manifest checksum")
    m: Record = json.loads(raw)
    require(m["codec"] == CODEC, "unknown codec")
    layout = Layout(**m["layout"])
    if model is not None:
        require(m["base"] == model.identity and model.layout == layout and model.fixed == m["fixed_bytes"],
                "different base model")
    keys = layout.keys()
    require(len(keys) == len(m["records"]), "missing unit")
    total = m["fixed_bytes"]
    for (l, e), item in zip(keys, m["records"]):
        check_record(folder, item, label(l, e))
        total += item["bytes"]
    require(total == m["weight_bytes"] <= m["limit"], "weight budget")
    if model is not None:
        for (l, e), item in zip(keys, m["records"]):
            u = model.get(l, e)
            require([list(w.shape) for w in u.matrices] == item["shapes"], "shape mismatch")
            model.put(l, e, restore(u, (folder/item["file"]).read_bytes(), item["bits"]))
    return m


ASSETS = {"config.json", "generation_config.json", "tokenizer.model", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}


def bundle(checkpoint: Path, folder: Path, out: Path) -> None:
    """Carry a verified overlay with just the unchanged tensors and tokenizer."""
    model = Mixtral(checkpoint)
    manifest = verify(folder, model)
    files = importlib.import_module("safetensors.numpy")
    skip = {f"model.layers.{l}.mlp.experts.{p}" for l in range(model.layout.layers)
            for p in ("gate_up_proj", "down_proj")}
    state = model.model.state_dict()
    require(skip <= state.keys(), "unsupported Mixtral parameter names")
    trunk = {k: v.numpy() for k, v in state.items() if k not in skip}
    require(sum(v.nbytes for v in trunk.values()) == model.fixed,
            "bundle requires untied FP32 Mixtral tensors")
    out.mkdir(parents=True, exist_ok=False)
    commit(out/"trunk.safetensors", files.save(trunk))
    for name in ASSETS:
        if (checkpoint/name).is_file():
            commit(out/name, (checkpoint/name).read_bytes())
    require(any((out/p).is_file() for p in ("tokenizer.model", "tokenizer.json")), "unsupported tokenizer")
    for name in ["manifest.json", "manifest.sha256", *(r["file"] for r in manifest["records"])]:
        commit(out/"pack"/name, (folder/name).read_bytes())
    verify(out/"pack")
    checks = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file()}
    commit(out/"bundle.json", json_bytes(checks))
    print(f"Store separately the bundle.json SHA-256 {digest(out/'bundle.json')}")


def expand(root: Path, out: Path) -> None:
    """Materialize an untied FP32 checkpoint without the original experts."""
    checks = json.loads((root/"bundle.json").read_bytes())
    actual = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*")
              if p.is_file() and p != root/"bundle.json"}
    require(checks == actual and "config.json" in checks, "bundle checksum or inventory mismatch")
    m = verify(root/"pack")
    spec = Layout(**m["layout"])
    files = importlib.import_module("safetensors.numpy")
    state = files.load_file(root/"trunk.safetensors")
    require(sum(v.nbytes for v in state.values()) == m["fixed_bytes"], "trunk size mismatch")
    shapes = [[spec.hidden, spec.width], [spec.hidden, spec.width], [spec.width, spec.hidden]]
    for layer in range(spec.layers):
        units = []
        for expert in range(spec.experts):
            item = m["records"][layer*spec.experts + expert]
            require(item["shapes"] == shapes, "expert shapes differ")
            raw = (root/"pack"/item["file"]).read_bytes()
            bits = item["bits"]
            blank = Unit(tuple(np.zeros((a, b), np.float32) for a, b in shapes))
            if bits == 32:
                unit = Unit(tuple(x.reshape(shape) for x, shape in zip(
                    np.split(np.frombuffer(raw, "<f4"), 3), shapes, strict=True)))
            else:
                unit = blank.read(raw, bits)
            units.append(unit.matrices)
        prefix = f"model.layers.{layer}.mlp.experts."
        state[prefix+"gate_up_proj"] = np.stack([np.vstack((a, b)) for a, b, _ in units])
        state[prefix+"down_proj"] = np.stack([c for _, _, c in units])
    out.mkdir(parents=True, exist_ok=False)
    for name in ASSETS.intersection(actual):
        commit(out/name, (root/name).read_bytes())
    commit(out/"model.safetensors", files.save(state, metadata={"format": "pt"}))


def self_test() -> None:
    assert widths("9,3,8") == [3, 8, 9]
    assert label(2, 17) == "L0002-E0017"
    c = choice(dict(unit="a", bits=3, bytes=9, loss={"x": 2., "y": 6.}), {"x": .25, "y": .75})
    assert c.harm == 5. and c.resources == (9,)
    with tempfile.TemporaryDirectory() as temp:
        p = Path(temp)/"file"
        commit(p, b"one")
        try:
            commit(p, b"two")
        except ValueError as exc:
            assert "checksum" in str(exc) and p.read_bytes() == b"one"
        else:
            raise AssertionError("overwritten record")
    print("pack OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", required=True)
    p.parse_args()
    self_test()
