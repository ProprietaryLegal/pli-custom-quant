#!/usr/bin/env python3
"""Measure capacity, price a layout and time checked kernels. See references/machine.md."""
# Copyright 2026 PLI Labs (Proprietary Legal Intelligence). Apache-2.0.
# Adapted from PLI Volta Builder's mem_sampler.py, kernel_judge.py and
# speed_band.py and PLI's Volta V100 research (method/kernel-building.md).
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import runpy
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

Record = dict[str, Any]
Array = NDArray[Any]
MIB = 1 << 20


class Wrong(Exception):
    """A checked result was wrong."""


class Inconclusive(Exception):
    """The evidence cannot establish correctness or speed."""


def cards() -> list[Record]:
    fields = "index,name,compute_cap,driver_version,memory.total,memory.free"
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                   "--format=csv,noheader,nounits"], text=True)
    devices: dict[str, Record] = {}
    for index, name, arch, driver, total, free in csv.reader(raw.splitlines(), skipinitialspace=True):
        key = f"GPU{int(index)}"
        if (total, free) == ("[N/A]", "[N/A]") and key not in devices:  # as a DGX Spark answers: the card lives in the machine's own memory
            devices[key] = dict(model=name, compute_cap=arch, driver=driver, memory="shared")
            continue
        if key in devices or not 0 <= int(free) <= int(total) or int(total) == 0:
            raise Inconclusive("invalid device snapshot")
        devices[key] = dict(model=name, compute_cap=arch, driver=driver,
                            total_bytes=int(total) * MIB, free_bytes=int(free) * MIB)
    if not devices:
        raise Inconclusive("no NVIDIA memory samples")
    if len(devices) == 1:
        return list(devices.values())
    topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    lines = [line.split() for line in topo.splitlines() if line.strip()]
    order = lines[0][:len(devices)] if lines else []
    rows = {p[0]: p[1:1 + len(order)] for p in lines[1:] if p[0] in devices}
    if set(order) != devices.keys() or rows.keys() != devices.keys():
        raise Inconclusive("topology and memory samples disagree")
    for i, name in enumerate(order):
        if len(rows[name]) != len(order) or rows[name][i] != "X":
            raise Inconclusive("incomplete link matrix")
        devices[name]["links"] = rows[name]
    return [devices[key] for key in order]


def mac_memory(sysctl: str, vm_stat: str) -> dict[str, int]:
    """From `sysctl hw.memsize iogpu.wired_limit_mb` and `vm_stat`. Available: free, speculative and inactive pages. The limit is what the card may hold of the shared memory."""
    told = {k: int(v) for k, v in (line.split(": ") for line in sysctl.splitlines())}
    page = int(vm_stat.partition("page size of ")[2].split()[0])
    pages = {k: int(v.strip().rstrip(".")) for k, _, v in (line.partition(":") for line in vm_stat.splitlines()[1:]) if v.strip()}
    ram = {"MemTotal:": told["hw.memsize"],
           "MemAvailable:": page * sum(pages[f"Pages {kind}"] for kind in ("free", "speculative", "inactive"))}
    if limit := told.get("iogpu.wired_limit_mb"):  # 0: the system's own rule, which it does not tell
        ram["card_limit"] = limit * MIB
    return ram


def inventory(drive: Path, nvidia: bool) -> Record:
    if sys.platform == "darwin":
        ram = mac_memory(*(subprocess.check_output(call, text=True) for call in (["sysctl", "hw.memsize", "iogpu.wired_limit_mb"], ["vm_stat"])))
    else:
        ram = {p[0]: int(p[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
               if (p := line.split()) and p[0] in {"MemTotal:", "MemAvailable:"} and p[-1] == "kB"}
    disk = shutil.disk_usage(drive)
    result: Record = dict(
        utc=datetime.now(timezone.utc).isoformat(), logical_cpus=os.cpu_count(),
        total_ram_bytes=ram["MemTotal:"], available_ram_bytes=ram["MemAvailable:"],
        drive_total_bytes=disk.total, drive_free_bytes=disk.free,
    )
    if "card_limit" in ram:
        result["card_limit_bytes"] = ram["card_limit"]
    if nvidia:
        result["devices"] = cards()
    return result


def unique(pairs: list[tuple[str, object]]) -> Record:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON key")
    return out


def fields(value: object, required: str = "", optional: str = "") -> Record:
    if not isinstance(value, dict) or not value or any(not key.strip() for key in value):
        raise ValueError(f"expected a nonempty object with named entries {required}")
    if required:
        missing = set(required.split()) - value.keys()
        extra = value.keys() - set((required + " " + optional).split())
        if missing or extra:
            raise ValueError(f"missing {sorted(missing)}, unexpected {sorted(extra)}")
    return value


def label(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text for source, stage or form")
    return value


def number(value: object, name: str, zero: bool = False) -> float:
    if (isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 or zero and value == 0)):
        return float(value)
    raise ValueError(f"{name} must be finite and " + ("nonnegative" if zero else "positive"))


def count(value: object, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def dimensions(value: object, length: int, name: str) -> list[int]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} requires {length} integers")
    return [count(v, name) for v in value]


def sizes(shapes: list[list[int]], form: Record) -> list[int]:
    """Round each axis to a whole block, then each matrix to the record alignment."""
    if "bytes" in form:
        return dimensions(fields(form, "bytes")["bytes"], len(shapes), "bytes")
    fields(form, "tile", "fixed_bytes align_bytes")
    h, w, size = dimensions(form["tile"], 3, "tile")
    fixed = count(form.get("fixed_bytes", 0), "fixed_bytes", 0)
    align = count(form.get("align_bytes", 1), "align_bytes")
    raw = [((n + h - 1) // h) * ((k + w - 1) // w) * size + fixed for n, k in shapes]
    return [(b + align - 1) // align * align for b in raw]


def price(item: object) -> Record:
    a = fields(item, "count reads matrices forms use")
    copies = count(a["count"], "count")
    reads = count(a["reads"], "reads", 0)
    if not isinstance(a["matrices"], list) or not a["matrices"]:
        raise ValueError("give at least one matrix [outputs, inputs]")
    shapes = [dimensions(pair, 2, "matrix") for pair in a["matrices"]]
    table: Record = {}
    for name, spec in fields(a["forms"]).items():
        parts = sizes(shapes, fields(spec))
        unit = sum(parts)
        table[name] = dict(matrix_bytes=parts, unit_bytes=unit, weight_bytes=unit * copies,
                           read_bytes=unit * reads)
    if label(a["use"]) not in table:
        raise ValueError(f"unknown form {a['use']}")
    return table


def reserves(value: object, name: str, needed: set[str]) -> int:
    held = fields(value)
    if missing := needed - held.keys():
        raise ValueError(f"{name} needs explicit reserves for {sorted(missing)}")
    return sum(count(v, k, 0) for k, v in held.items())


def table(spec: object) -> Record:
    """A table of which a step reads a few rows, wherever it lies: its bytes, and the time of `reads` rows a step, `at_once` of them waiting together."""
    t = fields(spec, "memory rows row_bytes reads at_once wait_us read_GB_s")
    row, reads = count(t["row_bytes"], "row_bytes"), count(t["reads"], "reads", 0)
    rounds = -(-reads // count(t["at_once"], "at_once"))
    us = rounds * number(t["wait_us"], "wait_us", zero=True) + reads * row / (1000 * number(t["read_GB_s"], "read_GB_s"))
    return dict(memory=label(t["memory"]), weight_bytes=count(t["rows"], "rows") * row, read_bytes=reads * row, read_us=us)


def budget(data: object) -> Record:
    a = fields(data, "source target_tokens_s tokens_per_step other_us devices", "memories tables")
    us = 1e6 * number(a["tokens_per_step"], "tokens_per_step") / number(a["target_tokens_s"], "target_tokens_s")
    other = number(a["other_us"], "other_us", zero=True)
    # Memory that several share: the RAM a card has in common with the processor, the RAM or the drive beside a card.
    memories: Record = {}
    for name, spec in fields(a["memories"]).items() if "memories" in a else ():
        m = fields(spec, "free_bytes reserve_bytes")
        memories[name] = dict(slack_bytes=count(m["free_bytes"], "free_bytes", 0) - reserves(m["reserve_bytes"], name, {"system", "margin"}), holds={})

    def put(memory: str, name: str, size: int) -> None:
        if memory not in memories:
            raise ValueError(f"{name} lies in {memory}, which is not among the memories")
        memories[memory]["holds"][name] = size
        memories[memory]["slack_bytes"] -= size

    stages: dict[str, float] = {}
    devices: Record = {}
    for name, spec in fields(a["devices"]).items():
        shared = isinstance(spec, dict) and "memory" in spec
        d = fields(spec, f"stage {'memory' if shared else 'free_bytes'} reserve_bytes read_GB_s items")
        stage = label(d["stage"])
        reserve = reserves(d["reserve_bytes"], name, {"chats", "buffers", "drafter", "margin"})
        items = fields(d["items"])
        tables = {k: price(v) for k, v in items.items()}
        chosen = [tables[k][v["use"]] for k, v in items.items()]
        weights = sum(row["weight_bytes"] for row in chosen)
        reads = sum(row["read_bytes"] for row in chosen)
        read_us = reads / (1000 * number(d["read_GB_s"], "read_GB_s"))
        stages[stage] = max(stages.get(stage, 0.0), read_us)
        devices[name] = dict(stage=stage, use={k: v["use"] for k, v in items.items()},
                             items=tables, weight_bytes=weights, read_bytes=reads, read_us=read_us)
        if shared:
            put(label(d["memory"]), name, weights + reserve)
            devices[name]["memory"] = d["memory"]
        else:
            available = count(d["free_bytes"], "free_bytes", 0) - reserve
            devices[name].update(weight_limit_bytes=available, slack_bytes=available - weights)
    lookups = {name: table(spec) for name, spec in fields(a["tables"]).items()} if "tables" in a else {}
    for name, held in lookups.items():
        put(held["memory"], name, held["weight_bytes"])
    serial = other + sum(stages.values()) + sum(held["read_us"] for held in lookups.values())
    fits = all(d["slack_bytes"] >= 0 for d in (*memories.values(), *(d for d in devices.values() if "slack_bytes" in d))) and serial <= us
    result = dict(source=label(a["source"]), estimate="serial stages with parallel ranks",
                  devices=devices, stage_read_us=stages, serial_us=serial, budget_us=us,
                  slack_us=us - serial, fits=fits)
    if memories:
        result.update(memories=memories, tables=lookups)
    return result


class Trial(NamedTuple):
    form: str
    size: int
    expected: Array
    reset: Callable[[], None]
    launch: Callable[[], None]
    sync: Callable[[], None]
    read: Callable[[], Array]


def cpu_matrix(form: str, m: int, n: int, k: int) -> tuple[Any, ...]:
    if form not in {"f32", "i8"}:
        raise ValueError(f"no CPU matrix kernel for {form}, supply --kernel")
    # Same bounded integer operands in both formats. No scales or rounding loss.
    rng = np.random.default_rng(0)
    x, w = (rng.integers(-7, 8, shape, dtype=np.int8) for shape in [(m, k), (n, k)])
    if form == "f32":
        x, w = x.astype(np.float32), w.astype(np.float32)
    out = np.empty((m, n), dtype=np.float32 if form == "f32" else np.int32)

    def launch() -> None:
        np.matmul(x, w.T, dtype=out.dtype, out=out)

    return x, w, w.nbytes, lambda: out.fill(-2**30), launch, lambda: None, lambda: out


def cpu_copy(form: str, src: Array) -> tuple[Callable[[], Any], ...]:
    if form != "copy":
        raise ValueError(f"no CPU copy kernel for {form}, supply --kernel")
    dst = np.empty_like(src)
    return (lambda: np.bitwise_not(src, out=dst), lambda: np.copyto(dst, src),
            lambda: None, lambda: dst)


def tensor(v: object, shape: tuple[int, ...], name: str) -> Array:
    a = np.asarray(v)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise Wrong(f"wrong {name}, need finite numeric values of shape {shape}")
    return a


def matrices(forms: list[str], prepare: Callable[..., Any], m: int, n: int, k: int) -> list[Trial]:
    cases = []
    first_x = None
    for form in forms:
        inputs, decoded, size, reset, launch, sync, read = prepare(form, m, n, k)
        x = tensor(inputs, (m, k), "inputs").astype(np.float64)
        if first_x is not None and not np.array_equal(x, first_x):
            raise Inconclusive("forms received different inputs")
        first_x = x
        w = tensor(decoded, (n, k), "decoded weights")
        ref = x @ w.astype(np.float64).T
        cases.append(Trial(form, count(size, "record bytes"), ref, reset, launch, sync, read))
    return cases


def timings(cases: list[Trial], warmup: int, repeats: int, rtol: float, atol_rms: float) -> list[Record]:
    # PLI kernel_judge.py scales absolute error by the reference RMS.
    limits: dict[str, Array] = {}
    laps: dict[str, list[float]] = {c.form: [] for c in cases}
    bits: dict[str, tuple[str, bytes]] = {}
    errors = {c.form: 0.0 for c in cases}
    for c in cases:
        if c.expected.ndim == 1:  # raw copy
            continue
        with np.errstate(over="raise", invalid="raise"):
            rms = math.sqrt(float(np.mean(np.square(c.expected))))
            bound = atol_rms * rms + rtol * np.abs(c.expected)
        if not np.isfinite(bound).all() or np.all(0.5 * np.abs(c.expected) <= bound):
            raise Inconclusive(f"{c.form} reference or tolerance accepts half-scale output")
        limits[c.form] = bound

    for lap in range(-warmup, repeats):
        for c in (cases if lap % 2 == 0 else reversed(cases)):
            c.reset()
            c.sync()
            start = time.perf_counter_ns()
            c.launch()
            c.sync()
            elapsed = time.perf_counter_ns() - start
            got = tensor(c.read(), c.expected.shape, c.form + " result")
            if c.form in limits:
                delta = np.abs(got.astype(np.float64) - c.expected)
                errors[c.form] = max(errors[c.form], float(delta.max()))
                if np.any(delta > limits[c.form]):
                    raise Wrong(f"{c.form} wrong result in lap {lap}, max error {delta.max()}")
                sample = (got.dtype.str, got.tobytes())
                if bits.setdefault(c.form, sample) != sample:
                    raise Wrong(f"{c.form} repeat changed bits in lap {lap}")
            elif got.dtype != np.uint8 or not np.array_equal(got, c.expected):
                raise Wrong(f"{c.form} wrong copy")
            if elapsed <= 0:
                raise Inconclusive("timer did not advance")
            if lap >= 0:
                laps[c.form].append(elapsed / 1000)
    results = []
    for c in cases:
        times = laps[c.form]
        middle = statistics.median(times)
        results.append(dict(form=c.form, rows=c.expected.shape[0] if c.form in limits else None,
                            bytes=c.size, laps_us=times, median_us=middle,
                            GB_s=c.size / (1000 * middle), max_abs=errors[c.form]))
    return results


def measure(a: argparse.Namespace) -> Record:
    warmup = count(a.warmup, "warmup")
    repeats = count(a.repeats, "repeats", 3)
    forms: list[str] = a.forms
    if len(set(forms)) != len(forms) or not all(f.strip() for f in forms):
        raise ValueError("give distinct nonempty forms")
    settings: Record = dict(utc=datetime.now(timezone.utc).isoformat(), warmup=warmup,
                            repeats=repeats, mode=a.command, numpy=np.__version__,
                            backend="adapter" if a.kernel else "NumPy CPU arithmetic")
    results = []
    if a.command == "copy":
        size = count(a.mib, "mib") * MIB
        src = np.random.default_rng(0).integers(0, 256, size, dtype=np.uint8)
        src.flags.writeable = False
        prepare = runpy.run_path(str(a.kernel))["prepare_copy"] if a.kernel else cpu_copy
        cases = [Trial(f, size, src, *prepare(f, src)) for f in forms]
        results.extend(timings(cases, warmup, repeats, 0, 0))
    else:
        n, k = dimensions(a.shape, 2, "shape")
        rows = [count(m, "rows") for m in a.rows]
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate row counts")
        r = number(a.rtol, "rtol", zero=True)
        t = number(a.atol_rms, "atol-rms", zero=True)
        settings.update(shape=[n, k], rtol=r, atol_rms=t)
        prepare = runpy.run_path(str(a.kernel))["prepare"] if a.kernel else cpu_matrix
        for m in rows:
            results.extend(timings(matrices(forms, prepare, m, n, k), warmup, repeats, r, t))
    return dict(**settings, results=results)


def self_test() -> None:
    # Four tiles of four bytes plus one header byte, aligned to eight.
    padded = sizes([[3, 5]], dict(tile=[2, 3, 4], fixed_bytes=1, align_bytes=8))
    if padded != [24]:
        raise AssertionError("expected 24 bytes after padding")
    if sizes([[2304, 5120]], dict(tile=[1, 32, 17])) != [6266880]:
        raise AssertionError("FP4 bytes disagree with the PLI tensor census")
    try:
        count(-1, "bytes")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a negative byte count")
    # What a Mac of 16 GiB said on 2026-12-29: 5381 + 2981 + 307675 pages of 16384 bytes; its card may hold 12288 MiB.
    mac = mac_memory("hw.memsize: 17179869184\niogpu.wired_limit_mb: 12288\n", "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                     "Pages free:                                5381.\nPages inactive:                          307675.\nPages speculative:                         2981.\n")
    if mac != {"MemTotal:": 17179869184, "MemAvailable:": 316037 * 16384, "card_limit": 12884901888}:
        raise AssertionError(f"wrong reading of a Mac's memory: {mac}")
    # A card and a table share 100 bytes: 10 + 5 reserved, 32 + 8 for the card, 4 rows of 10. 5 are left. Two rounds of 3 us and 20 bytes at 0.001 GB/s: 26 us.
    plan: Record = dict(source="by hand", target_tokens_s=20000, tokens_per_step=1, other_us=0,
                        memories=dict(ram=dict(free_bytes=100, reserve_bytes=dict(system=10, margin=5))),
                        devices=dict(card=dict(stage="A", memory="ram", reserve_bytes=dict(chats=8, buffers=0, drafter=0, margin=0), read_GB_s=0.002,
                                               items=dict(w=dict(count=2, reads=1, matrices=[[4, 4]], forms=dict(fp8=dict(tile=[1, 1, 1])), use="fp8")))),
                        tables=dict(rows=dict(memory="ram", rows=4, row_bytes=10, reads=2, at_once=1, wait_us=3, read_GB_s=0.001)))
    got = budget(plan)
    if (got["memories"]["ram"]["slack_bytes"], got["serial_us"], got["fits"]) != (5, 8 + 26, True):
        raise AssertionError(f"wrong budget of a shared memory: {got}")
    plan["tables"]["rows"]["rows"] = 5
    if budget(plan)["fits"]:
        raise AssertionError("a shared memory was filled twice")
    # 3*2 + 4*1 = 10. A half-scale result must fail.
    x, w = np.array([[3, 4]]), np.array([[2, 1]])
    out = np.empty((1, 1), dtype=np.float64)
    def multiply() -> None:
        np.matmul(x, w.T, out=out)

    case = Trial("dot", w.nbytes, np.array([[10.0]]), lambda: out.fill(np.nan),
                 multiply, lambda: None, lambda: out)
    timings([case], 1, 3, 0, 0)
    try:
        timings([case._replace(launch=lambda: out.fill(5))], 1, 3, 0, 0)
    except Wrong:
        pass
    else:
        raise AssertionError("accepted a wrong scale")
    timings(matrices(["f32", "i8"], cpu_matrix, 2, 3, 4), 1, 3, 0, 0)
    print("machine self-test PASS")


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        self_test()
        return 0
    parser = argparse.ArgumentParser(description=__doc__, epilog="--self-test runs CPU checks")
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="Linux RAM and disk, optionally NVIDIA memory and links")
    inv.add_argument("--drive", type=Path, default=Path("."))
    inv.add_argument("--nvidia", action="store_true", help="owner only, invokes nvidia-smi")
    sub.add_parser("budget", help="check one placement").add_argument("plan", type=Path)
    bench = sub.add_parser("bench", help="time matrix formats")
    bench.add_argument("--shape", type=int, nargs=2, metavar=("OUT", "IN"), required=True)
    bench.add_argument("--rows", type=int, nargs="+", default=[1, 6])
    bench.add_argument("--rtol", type=float, default=0)
    bench.add_argument("--atol-rms", type=float, default=0)
    copy = sub.add_parser("copy", help="time a checked buffer copy")
    copy.add_argument("--mib", type=int, required=True)
    for p in (bench, copy):
        p.add_argument("--forms", nargs="+", default=["copy"] if p is copy else ["f32", "i8"])
        p.add_argument("--kernel", type=Path, help="execute a trusted local Python adapter")
        p.add_argument("--warmup", type=int, default=2)
        p.add_argument("--repeats", type=int, default=9)
    if not argv:
        parser.print_help()
        return 2
    a = parser.parse_args(argv)
    try:
        if a.command == "inventory":
            result = inventory(a.drive, a.nvidia)
        elif a.command == "budget":
            result = budget(json.loads(a.plan.read_text(encoding="utf-8"), object_pairs_hook=unique))
        else:
            result = measure(a)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if result.get("fits") is False else 0
    except Wrong as e:
        print("FAIL", e, file=sys.stderr)
        return 1
    except (ValueError, TypeError, OverflowError) as e:
        parser.error(str(e))
    except (Inconclusive, KeyError, OSError, subprocess.CalledProcessError, FloatingPointError) as e:
        print("INCONCLUSIVE", e, file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
