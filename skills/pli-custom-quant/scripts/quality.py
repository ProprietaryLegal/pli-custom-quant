#!/usr/bin/env python3
# PLI Labs, Apache-2.0. Adapted from PLI weights_closeness.py and tools/closeness.py.
"""Score aligned full logits on held-out texts. See references/proof.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

import numpy as np
from numpy.typing import NDArray

Logits = NDArray[np.float32]
Document = tuple[str, Logits, Logits, Logits]
Groups = dict[str, list[list[float]]]
METRICS = ("agreement", "clear_miss", "kl")
DRAWS, SEED = 4000, 1223  # PLI weights_closeness.py, summary()
Verdict = Literal["pass", "fail", "inconclusive"]


class Invalid(ValueError):
    """Safe to print even when the input is private."""


class Estimate(TypedDict):
    texts: int
    positions: int
    agreement: float
    clear_miss: float
    kl: float
    ci95: dict[str, list[float]] | None


class Report(TypedDict):
    by_kind: dict[str, Estimate]
    floor: dict[str, Estimate]
    delta: dict[str, Estimate]


def _log_probs(block: Logits) -> NDArray[np.float64]:
    if not np.isfinite(block).all():
        raise Invalid("logits must be finite")
    x = block.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def compare(reference: Logits, candidate: Logits) -> dict[str, float]:
    """Return agreement and clear misses per position, and mean KL(ref || candidate)."""
    for data in (reference, candidate):
        if not isinstance(data, np.ndarray) or data.dtype != np.float32:
            raise Invalid("expected float32 logits")
        if data.ndim != 2 or not len(data) or data.shape[1] < 2:
            raise Invalid("expected positions by vocabulary with at least two columns")
    if reference.shape != candidate.shape:
        raise Invalid("logit shapes differ")
    n, width = reference.shape
    step = max(1, (1 << 20) // width)
    same = clear = 0
    kl = 0.0
    for start in range(0, n, step):
        a = reference[start:start + step]
        b = candidate[start:start + step]
        p, q = _log_probs(a), _log_probs(b)
        miss = a.argmax(1) != b.argmax(1)
        top = np.partition(a, -2, axis=1)[:, -2:].astype(np.float64)
        same += int((~miss).sum())
        clear += int((miss & (top[:, 1] - top[:, 0] >= 1)).sum())
        kl += float((np.exp(p) * (p - q)).sum())
    return {"agreement": same / n, "clear_miss": clear / n, "kl": max(0.0, kl / n)}


def _summarize(documents: Iterable[Document]) -> Report:
    # Only the text lengths and six scores stay in memory between captures.
    groups: Groups = {}
    width: int | None = None
    for kind, ref, repeat, candidate in documents:
        if not isinstance(kind, str) or not kind.strip():
            raise Invalid("each text needs a kind")
        measured, floor = compare(ref, candidate), compare(ref, repeat)
        if width is not None and width != ref.shape[1]:
            raise Invalid("vocabulary sizes differ across texts")
        width = ref.shape[1]
        groups.setdefault(kind, []).append(
            [len(ref), *(side[key] for side in (measured, floor) for key in METRICS)]
        )
    return summarize(groups)


def summarize(groups: Groups) -> Report:
    """From every text's length and its six means, candidate first, then the repeat, in the order of METRICS."""
    if not groups:
        raise Invalid("no held-out texts")

    result: Report = {"by_kind": {}, "floor": {}, "delta": {}}
    rng = np.random.default_rng(SEED)
    for kind, rows in sorted(groups.items()):
        n = len(rows)
        data = np.asarray(rows, dtype=np.float64)
        sizes = data[:, 0]
        totals = data[:, 1:] * sizes[:, None]
        means = totals.sum(0) / sizes.sum()
        point = np.concatenate((means, means[:3] - means[3:]))
        intervals = None
        if n > 1:
            draws = np.empty((DRAWS, 6))
            # Draw whole texts together across both runs and all metrics.
            for start in range(0, DRAWS, 64):
                batch = draws[start:start + 64]
                ids = rng.integers(0, n, (len(batch), n))
                batch[:] = totals[ids].sum(1) / sizes[ids].sum(1)[:, None]
            paired = np.column_stack((draws, draws[:, :3] - draws[:, 3:]))
            intervals = np.quantile(paired, (0.025, 0.975), axis=0).T
        for i, table in enumerate((result["by_kind"], result["floor"], result["delta"])):
            j = 3 * i
            table[kind] = Estimate(
                texts=n, positions=int(sizes.sum()), agreement=float(point[j]),
                clear_miss=float(point[j + 1]), kl=float(point[j + 2]),
                ci95=None if intervals is None else {
                    key: intervals[j + k].tolist() for k, key in enumerate(METRICS)
                },
            )
    return result


def report(documents: list[Document]) -> Report:
    """Group (kind, reference, reference repeat, candidate) by kind, weighting positions equally."""
    return _summarize(documents)


class Rule(NamedTuple):
    min_texts_per_kind: int
    min_agreement: float
    max_clear_miss: float
    max_kl: float
    max_extra_kl: float


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Invalid("duplicate rule key")
    return obj


def parse_rule(raw: bytes) -> Rule:
    obj = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(obj, dict) or not isinstance(obj.pop("_credit", ""), str):
        raise Invalid("expected a rule object")
    if set(obj) != set(Rule._fields):
        raise Invalid("rule keys differ from templates/rule.json")
    count = obj.pop("min_texts_per_kind")
    if type(count) is not int or count < 2:
        raise Invalid("min_texts_per_kind must be an integer of at least two")
    for key, x in obj.items():
        limit = 1 if key in ("min_agreement", "max_clear_miss") else math.inf
        if type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= limit:
            raise Invalid(f"invalid limit for {key}")
    return Rule(count, **obj)


def judge_report(data: Report, rule: Rule) -> tuple[Verdict, list[str]]:
    failed, uncertain, unusable = [], [], []
    limits = (rule.min_agreement, rule.max_clear_miss, rule.max_kl)
    for kind, row in data["by_kind"].items():
        floor = data["floor"][kind]["ci95"]
        ci, delta = row["ci95"], data["delta"][kind]["ci95"]
        if row["texts"] < rule.min_texts_per_kind or ci is None or floor is None or delta is None:
            unusable.append(f"{kind} has too few texts")
            continue
        for key, limit in zip(METRICS, limits, strict=True):
            if (floor[key][0] < limit if key == "agreement" else floor[key][1] > limit):
                unusable.append(f"{kind} repeat outside {key} budget")
        for key, (low, high), limit in (
            ("agreement", ci["agreement"], rule.min_agreement),
            ("clear_miss", ci["clear_miss"], rule.max_clear_miss),
            ("kl", ci["kl"], rule.max_kl),
            ("extra_kl", delta["kl"], rule.max_extra_kl),
        ):
            if key == "agreement":
                low, high, limit = -high, -low, -limit
            if low > limit:
                failed.append(f"{kind} exceeds {key} loss budget")
            elif high > limit:
                uncertain.append(f"{kind} interval crosses {key} limit")
    if unusable:
        return "inconclusive", unusable
    if failed:
        return "fail", failed
    return ("inconclusive", uncertain) if uncertain else ("pass", [])


class Text(NamedTuple):
    kind: str
    positions: int
    width: int
    digest: str


def parse_panel(raw: bytes) -> list[Text]:
    texts: list[Text] = []
    seen: set[str] = set()
    for i, line in enumerate(raw.decode().splitlines(), 1):
        match = re.fullmatch(r"([a-zA-Z][a-zA-Z0-9_-]{0,47}) ([1-9][0-9]*) ([1-9][0-9]*) ([0-9a-f]{64})", line)
        if not match:
            raise Invalid(f"invalid panel line {i}, expected kind positions vocabulary sha256")
        kind, rows, width, digest = match.groups()
        if digest in seen:
            raise Invalid(f"duplicate text on panel line {i}")
        if int(width) < 2 or (texts and int(width) != texts[0].width):
            raise Invalid(f"invalid vocabulary size on panel line {i}")
        seen.add(digest)
        texts.append(Text(kind, int(rows), int(width), digest))
    if not texts:
        raise Invalid("empty panel")
    return texts


def receipt(spec: bytes, panel: bytes) -> str:
    return hashlib.sha256(hashlib.sha256(spec).digest() + panel).hexdigest()


def _captures(root: Path, texts: list[Text]) -> Iterator[Document]:
    roles = ("reference", "reference_repeat", "candidate")
    expected = {t.digest + ".npy" for t in texts}
    files: set[tuple[int, int]] = set()
    for role in roles:
        folder = root / role
        if not folder.is_dir() or {p.name for p in folder.iterdir()} != expected:
            raise Invalid(f"{role} files differ from the registered panel")
        for name in expected:
            st = (folder / name).stat()
            identity = st.st_dev, st.st_ino
            if identity in files:
                raise Invalid("each capture needs a distinct file")
            files.add(identity)
    for i, t in enumerate(texts, 1):
        matrices: list[Logits] = []
        for role in roles:
            path = root / role / (t.digest + ".npy")
            with path.open("rb") as source:
                if source.read(6) != b"\x93NUMPY":
                    raise Invalid(f"{role} requires a .npy matrix on panel line {i}")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(x, np.ndarray) or x.shape != (t.positions, t.width):
                raise Invalid(f"{role} shape differs from panel line {i}")
            matrices.append(x)
        yield t.kind, matrices[0], matrices[1], matrices[2]


def _self_test() -> None:
    # Swapping probabilities 3/4 and 1/4 costs (3/4 - 1/4) ln(3).
    a = np.array([[math.log(3), 0]], dtype=np.float32)
    b = a[:, ::-1]
    scores = compare(a, b)
    if scores["agreement"] or scores["clear_miss"] != 1 or not math.isclose(
        scores["kl"], math.log(3) / 2, abs_tol=1e-7
    ):
        raise ArithmeticError("wrong score for reversed odds")
    if compare(a, a) != {"agreement": 1, "clear_miss": 0, "kl": 0}:
        raise ArithmeticError("identical logits differ")
    # Against a uniform candidate, KL is 3/4 ln(3) - ln(2).
    flat = np.zeros_like(a)
    if not math.isclose(compare(a, flat)["kl"], 0.75 * math.log(3) - math.log(2), abs_tol=1e-7):
        raise ArithmeticError("wrong KL direction")
    paired = report([("test", a, b, b), ("test", b, b, b)])["delta"]["test"]["ci95"]
    if paired is None or any(span != [0.0, 0.0] for span in paired.values()):
        raise ArithmeticError("identical runs must have zero paired differences")
    for invalid in (a[:0], a[:, :1], a * np.nan):
        try:
            compare(a, invalid)
        except Invalid:
            continue
        raise ArithmeticError("accepted malformed logits")
    rule = Rule(2, 0.75, 0.25, 1, 1)
    good, bad = ("test", a, a, a), ("test", b, b, a)
    for docs, expected in (
        ([good], "inconclusive"), ([good, good], "pass"),
        ([bad, bad], "fail"), ([good, bad], "inconclusive"),
    ):
        if judge_report(report(docs), rule)[0] != expected:
            raise ArithmeticError(f"expected {expected}")
    print("quality self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", type=Path, nargs="?", help="folder with panel.txt and captures")
    parser.add_argument("--rule", type=Path, help="limits from your copy of templates/rule.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true", help="print a commitment before capture")
    mode.add_argument("--check", metavar="SHA256", help="apply the previously registered rule")
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.run or args.rule:
            parser.error("--self-test takes no files")
        _self_test()
        return 0
    if not args.run or bool(args.rule) != (args.register or args.check is not None):
        parser.error("provide RUN alone, or RUN --rule FILE with --register or --check SHA256")

    try:
        raw = (args.run / "panel.txt").read_bytes()
        texts = parse_panel(raw)
        if args.rule:
            spec = args.rule.read_bytes()
            rule = parse_rule(spec)
            digest = receipt(spec, raw)
            if args.register:
                print(digest)
                return 0
            if digest != args.check:
                raise Invalid("panel or rule differs from registration")
        data = _summarize(_captures(args.run, texts))
        if not args.rule:
            print(json.dumps(data, allow_nan=False))
            return 0
        verdict, issues = judge_report(data, rule)
        print(json.dumps(dict(data, verdict=verdict, issues=issues), allow_nan=False))
        return {"pass": 0, "fail": 1, "inconclusive": 3}[verdict]
    except (ValueError, OSError, EOFError, OverflowError) as exc:
        error = str(exc) if isinstance(exc, Invalid) else f"cannot read panel, rule or logits ({type(exc).__name__})"
        print(json.dumps({"verdict": "inconclusive", "issues": [error]}))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
