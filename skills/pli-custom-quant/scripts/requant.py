#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Requantize a causal model of Transformers, one layer in memory at a time. See references/prices.md.

    others      what have others made of this model, and did they retrain it?
    texts       sets of texts for calibrating and for judging, the model's own answers among them
    rehearse    the first layers of this very model through all the steps below, and what the whole run will take
    prices      nats of KL that each matrix costs in each form
    gauge       which rule and damping: a few layers, priced by other texts
    make        round the matrices, by one of four rules
    judge       how far a quant's answers are from the original's, and whether the judge can see
    trials      a list of quants made, judged and compared one after another, with what was expected of each
    checkpoint  original and rounded matrices as one model that others can load
    engine      what a running server makes of a quant: its loss at the judge's places, sums still right, its speed beside another's
    untie       a copy of a model whose head is its table of words, with a head of its own

A run that stands still says where: kill -USR1 PROCESS writes it into the run's own output.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import resource
import signal
import sys
from pathlib import Path


def common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", type=Path, required=True, help="the original: a local folder with config.json and safetensors files")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0; for prices and make several, by commas")
    p.add_argument("--fast", action="store_true", help="on a card: matrices in FP16, all sums in FP32")
    p.add_argument("--memory", type=float, help="GiB of the card this program may take, where others use it too")
    p.add_argument("--rows", type=int, default=2, help="texts at once on the device")


def main() -> None:
    os.umask(0o077)
    faulthandler.register(signal.SIGUSR1, file=2, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if sys.argv[1:] == ["--self-test"]:
        print("requant: its tests are tests/test_requant.py")
        return
    sub = parser.add_subparsers(dest="command", required=True)
    try:
        import torch
        import checkpoint
        import gauge
        import judge
        import make
        import prices
        import rehearse
        import scipy  # only make --budget needs it, late in a list: say now that it is missing
        import texts
        import trials
        import walk
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e.name} is missing: python3 -m pip install -r requirements-models.txt") from e
    import engine
    import others

    others.add(sub)
    engine.add(sub)
    for part in (texts, rehearse, prices, gauge, make, judge, trials, checkpoint):
        part.add(sub, common)
    o = parser.parse_args()
    if getattr(o, "memory", None) and "," not in o.device:
        torch.cuda.set_per_process_memory_fraction(o.memory * 2**30 / torch.cuda.get_device_properties(o.device).total_memory, o.device)
    try:
        o.run(o)
    finally:
        if told := os.environ.get("REQUANT_TOLD"):  # what this step took, for trials and rehearse
            layers = [[what, number, seconds] for (what, number), seconds in walk.SPENT.items()]
            card = torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0
            most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            Path(told).write_text(json.dumps({"layers": layers, "card": card, "memory": most}))


if __name__ == "__main__":
    main()
