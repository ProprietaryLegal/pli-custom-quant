"""Choose one form per unit under separate byte and time limits. Generalizes PLI Labs' expert deal."""
from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from precision import require


@dataclass(frozen=True)
class Choice:
    unit: str
    form: str
    resources: tuple[int, ...]
    harm: float

    def __post_init__(self) -> None:
        require(isinstance(self.unit, str) and self.unit and isinstance(self.form, str) and self.form
                and math.isfinite(self.harm) and self.harm >= 0
                and all(type(x) is int and 0 <= x < 2**53 for x in self.resources), "invalid choice")


def select(options: list[Choice], limits: tuple[int, ...]) -> list[Choice]:
    """Binary multiple-choice knapsack. Each column can be bytes on one rank or time in ns."""
    require(limits and all(type(x) is int and 0 <= x < 2**53 for x in limits), "infeasible resource limit")
    require(options and all(len(x.resources) == len(limits) for x in options)
            and len({(x.unit, x.form) for x in options}) == len(options), "missing costs or duplicate form")
    opt = importlib.import_module("scipy.optimize")
    sparse = importlib.import_module("scipy.sparse")
    keys = list(dict.fromkeys(x.unit for x in options))
    owner = {k: i for i, k in enumerate(keys)}
    n, m = len(keys), len(options)
    unit = sparse.csc_matrix((np.ones(m), ([owner[x.unit] for x in options], np.arange(m))), shape=(n, m))
    cost = np.array([x.resources for x in options], dtype=np.float64).T
    matrix = sparse.vstack([unit, sparse.csc_matrix(cost)], format="csc")
    bounds = opt.LinearConstraint(matrix, np.r_[np.ones(n), np.zeros(len(limits))], np.r_[np.ones(n), limits])
    c = np.array([x.harm for x in options], np.float64)
    if c.max() > 0:
        c = c / c.max() * 1e6
    result = opt.milp(c, integrality=np.ones(m), bounds=opt.Bounds(0, 1), constraints=bounds,
                      options={"mip_rel_gap": 0.0})
    if result.status == 2:
        raise ValueError("infeasible budget for these forms")
    if not result.success:
        raise RuntimeError(f"INCONCLUSIVE allocation: {result.message}")
    chosen = [x for x, yes in zip(options, result.x) if yes > .5]
    require(len(chosen) == n and {x.unit for x in chosen} == set(keys)
            and all(sum(x.resources[j] for x in chosen) <= limit for j, limit in enumerate(limits)),
            "INCONCLUSIVE solver result failed integer check")
    return chosen


def plan(data: dict[str, Any]) -> list[Choice]:
    options = [Choice(x["unit"], x["form"], tuple(x["resources"]), x["harm"]) for x in data["options"]]
    return select(options, tuple(data["limits"]))


def self_test() -> None:
    # One byte left on each card. Keeping a saves 4 but takes both. Keeping b and c saves 6.
    options = [Choice(k, "small", (1, 1), e) for k, e in zip("abc", [4, 3, 3])]
    options += [Choice("a", "keep", (2, 2), 0), Choice("b", "keep", (2, 1), 0),
                Choice("c", "keep", (1, 2), 0)]
    assert {x.unit for x in select(options, (4, 4)) if x.form == "keep"} == {"b", "c"}
    print("allocation OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", type=Path)
    group.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        print(json.dumps([asdict(x) for x in plan(json.loads(args.plan.read_text()))], allow_nan=False))
