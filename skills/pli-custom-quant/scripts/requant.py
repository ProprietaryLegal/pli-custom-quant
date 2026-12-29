#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Requantize a causal model of Transformers, one layer in memory at a time. See references/prices.md.

    others      what have others made of this model, and did they retrain it?
    texts       sets of texts for calibrating and for judging, the model's own answers among them
    prices      nats of KL that each matrix costs in each form
    make        round the matrices, by one of four rules
    judge       how far a quant's answers are from the original's, and whether the judge can see
    checkpoint  original and rounded matrices as one model that others can load
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", type=Path, required=True, help="the original: a local folder with config.json and safetensors files")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--fast", action="store_true", help="on a card: matrices in FP16, all sums in FP32")
    p.add_argument("--memory", type=float, help="GiB of the card this program may take, where others use it too")
    p.add_argument("--rows", type=int, default=2, help="texts at once on the device")


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if sys.argv[1:] == ["--self-test"]:
        print("requant: its tests are tests/test_requant.py")
        return
    sub = parser.add_subparsers(dest="command", required=True)
    try:
        import torch
        import checkpoint
        import judge
        import make
        import prices
        import texts
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e.name} is missing: python3 -m pip install -r requirements-models.txt") from e
    import others

    others.add(sub)
    for part in (texts, prices, make, judge, checkpoint):
        part.add(sub, common)
    o = parser.parse_args()
    if getattr(o, "memory", None):
        torch.cuda.set_per_process_memory_fraction(o.memory * 2**30 / torch.cuda.get_device_properties(o.device).total_memory, o.device)
    o.run(o)


if __name__ == "__main__":
    main()
