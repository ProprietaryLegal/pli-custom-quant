"""Build, verify and replay a mixed reference pack. Paths are local, output stays private."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple

import numpy as np

from adapters import Mixtral, Network, Toy, digest
from allocate import select
from calibrate import SAMPLE, Document, capture, read, shares
from pack import CODEC, assemble, bundle, candidate, choice, commit, expand, json_bytes, sha, verify, widths
from precision import Rounding, require
from quality import METRICS, Rule, judge_report, parse_panel, parse_rule, receipt, report

HERE = Path(__file__).resolve().parent


def partition(value: str) -> tuple[int, int]:
    i, n = map(int, value.split("/"))
    require(0 <= i < n, "worker indices begin at zero")
    return i, n


class Registration(NamedTuple):
    rule: Rule
    panel: bytes
    receipt: str


def register(model: Network, docs: list[Document], out: Path, spec: bytes) -> Registration:
    rule = parse_rule(spec)
    binding = [model.identity, digest(out/"run.json"), digest(out/"pack"/"manifest.json")]
    panel = b""
    for d in docs:
        if d.split == "test":
            ids, width = model.panel_input(d.text)
            # The ordered positions are all rows, including the prediction after the last input.
            key = sha(json_bytes([binding, ids, width, "all rows"]))
            panel += f"{d.kind} {len(ids)} {width} {key}\n".encode()
    parse_panel(panel)
    return Registration(rule, panel, receipt(spec, panel))


def measure(model: Network, docs: list[Document], out: Path, reg: Registration | None = None) -> None:
    # Finish fitting and freeze the bytes before asking for any final-panel logits.
    tests = [d for d in docs if d.split == "test"]
    start = perf_counter()
    ref = [model.run(d.text) for d in tests]
    reference_s = perf_counter()-start
    repeat = [model.run(d.text) for d in tests]
    manifest = verify(out/"pack", model)
    start = perf_counter()
    new = [model.run(d.text) for d in tests]
    candidate_s = perf_counter()-start
    if reg:
        for t, a in zip(parse_panel(reg.panel), ref, strict=True):
            require(a.shape == (t.positions, t.width), "INCONCLUSIVE scoring positions differ")
    result = report([(d.kind, a, b, c) for d, a, b, c in zip(tests, ref, repeat, new, strict=True)])
    by_kind = result["by_kind"]
    mean = {k: float(np.mean([dict(r)[k] for r in by_kind.values()])) for k in METRICS}
    positions = sum(len(x) for x in ref)
    timing = dict(positions=positions, reference_seconds=reference_s, candidate_seconds=candidate_s,
                  reference_positions_s=positions/reference_s, candidate_positions_s=positions/candidate_s)
    summary: dict[str, Any] = dict(weight_bytes=manifest["weight_bytes"], mean=mean)
    scope = "CPU teacher forcing, expanded FP32, same-layout repeat"
    status = 0
    if reg:
        verdict, issues = judge_report(result, reg.rule)
        summary.update(verdict=verdict, issues=issues, receipt=reg.receipt)
        status = {"pass": 0, "fail": 1, "inconclusive": 3}[verdict]
    else:
        scope += ", descriptive only"
    payload = dict(**result, **summary, manifest_sha256=digest(out/"pack"/"manifest.json"), scope=scope)
    commit(out/"report.json", json_bytes(payload))
    # Timings belong to the individual run. An earlier observation is never overwritten.
    commit(out/f"cpu-{sha(json_bytes(timing))[:16]}.json", json_bytes(timing))
    print(json.dumps(dict(**summary, cpu=timing), allow_nan=False))
    if status:
        raise SystemExit(status)


def run(args: argparse.Namespace) -> None:
    docs = read(args.texts, args.private)
    mix = shares({d.kind for d in docs if d.split == "fit"}, json.loads(args.shares))
    model: Network
    if args.model == "mixtral":
        require(args.checkpoint, "mixtral requires --checkpoint")
        model = Mixtral(args.checkpoint)
    else:
        require(args.checkpoint is None, "toy models do not load checkpoints")
        model = Toy(args.model == "dense-toy")
    limit = args.budget - args.reserve
    require(args.reserve >= 0 and limit > model.fixed, "infeasible budget after reserves")
    require(args.damping > 0 and 0 <= args.own <= 1, "bad damping or routed fraction")
    out = args.out
    settings = dict(codec=CODEC, model=args.model, base=model.identity, texts=digest(args.texts),
                    mix=mix, bits=args.bits, damping=args.damping, rounding=args.rounding, own=args.own,
                    budget=args.budget, reserve=args.reserve,
                    program={f.name: digest(f) for f in sorted(HERE.glob("*.py"))})
    run_id = sha(json_bytes(settings))
    if args.check is not None:
        require((out/"run.json").read_bytes() == json_bytes(settings), "changed run")
        frozen = register(model, docs, out, (out/"rule.json").read_bytes())
        require(frozen.receipt == args.check and frozen.panel == (out/"panel.txt").read_bytes(),
                "rule, inputs or pack differ from registration")
        verify(out/"pack")
        measure(model, docs, out, frozen)
        return
    require(not (out/"panel.txt").exists() or args.register, "registered run requires --check")
    if args.register:
        require(not (out/"report.json").exists(), "already scored, use a fresh panel")
        parse_rule(args.register.read_bytes())
    commit(out/"run.json", json_bytes(settings))
    fit = capture(model, docs, "fit")
    judge = capture(model, docs, "judge")
    if args.save_rows:
        from io import BytesIO
        for split, captured in (("fit", fit), ("judge", judge)):
            for l, kinds in captured.items():
                for kind, rows in kinds.items():
                    buf = BytesIO()
                    np.savez(buf, x=rows.x, ids=rows.ids, weights=rows.weights)
                    commit(out/"rows"/f"L{l:02d}-{kind}.{split}.npz", buf.getvalue())
    part, total = args.worker or (0, 1)
    keys = model.layout.keys()
    require(total <= len(keys), "empty worker")
    options = []
    for l, e in keys[part::total]:
        unit = model.get(l, e)
        for bits in args.bits:
            item = candidate(out/"candidates", unit, fit[l], judge[l], mix, l, e,
                             bits, args.own, args.damping, run_id, Rounding(args.rounding))
            options.append(choice(item, mix))
    if args.worker:
        print(f"worker {part}/{total} finished {len(options)} records, no pack assembled")
        return
    selected = select(options, (limit-model.fixed,))
    assemble(out, model, selected, run_id, limit)
    if args.register:
        spec = args.register.read_bytes()
        frozen = register(model, docs, out, spec)
        commit(out/"rule.json", spec)
        commit(out/"panel.txt", frozen.panel)
        print(frozen.receipt)
        return
    measure(model, docs, out)


def answer(checkpoint: Path, folder: Path, prompt: Path, length: int) -> None:
    """Compare greedy continuations, outside the scoring panel."""
    require(length > 0, "positive length required")
    model = Mixtral(checkpoint)
    x = model.tokenizer(prompt.read_text(), return_tensors="pt")["input_ids"]
    require(x.shape[1]+length <= model.model.config.max_position_embeddings, "context exceeded")
    for name in ("reference", "candidate"):
        if name == "candidate":
            verify(folder, model)
        text = x
        start = perf_counter()
        with model.torch.inference_mode():
            for _ in range(length):
                nxt = model.model(input_ids=text, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
                text = model.torch.cat([text, nxt], dim=1)
                if nxt.item() == model.tokenizer.eos_token_id:
                    break
        seconds = perf_counter() - start
        suffix = text[0, x.shape[1]:]
        print(json.dumps(dict(arm=name, continuation=model.tokenizer.decode(suffix),
                              generated=len(suffix), cpu_no_cache_seconds=seconds), ensure_ascii=False))


def main() -> None:
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    sub = p.add_subparsers(dest="command")
    build = sub.add_parser("run", help="fit, allocate, pack and score")
    build.add_argument("model", choices=("toy", "dense-toy", "mixtral"))
    build.add_argument("out", type=Path)
    build.add_argument("--checkpoint", type=Path)
    build.add_argument("--budget", type=int, required=True, help="available bytes before reserves")
    build.add_argument("--reserve", type=int, default=0, help="bytes for cache, buffers and runtime")
    build.add_argument("--bits", type=widths, default="3,4,8")
    build.add_argument("--texts", type=Path, default=SAMPLE)
    build.add_argument("--private", action="store_true", help="allow local-only private calibration text")
    build.add_argument("--shares", default="{}", help="JSON object of weights by kind")
    build.add_argument("--rounding", choices=[r.value for r in Rounding], default="learned")
    build.add_argument("--damping", type=float, default=.3)
    build.add_argument("--own", type=float, default=.25)
    build.add_argument("--save-rows", action="store_true")
    mode = build.add_mutually_exclusive_group()
    mode.add_argument("--worker", type=partition, help="zero-based shard, e.g. 0/2. Omit to finish")
    mode.add_argument("--register", type=Path, help="freeze the pack and rule, print receipt and stop before scoring")
    mode.add_argument("--check", help="score an already registered pack using its receipt")
    sub.add_parser("verify").add_argument("folder", type=Path)
    b = sub.add_parser("bundle", help="save a standalone untied Mixtral pack with the unchanged trunk")
    b.add_argument("checkpoint", type=Path)
    b.add_argument("folder", type=Path)
    b.add_argument("out", type=Path)
    e = sub.add_parser("expand", help="unpack a Mixtral bundle to a local FP32 checkpoint")
    e.add_argument("folder", type=Path)
    e.add_argument("out", type=Path)
    a = sub.add_parser("answer", help="greedy Mixtral comparison, prints locally")
    a.add_argument("checkpoint", type=Path)
    a.add_argument("folder", type=Path)
    a.add_argument("prompt", type=Path)
    a.add_argument("--length", type=int, default=24)
    args = p.parse_args()
    if args.self_test:
        assert partition("1/3") == (1, 3)
        assert list(range(8))[1::3] == [1, 4, 7]
        print("quant OK")
    elif args.command == "run":
        try:
            run(args)
        except (ValueError, OSError) as exc:
            if args.check is None:
                raise
            print(f"INCONCLUSIVE registered check: {exc}", file=sys.stderr)
            raise SystemExit(3) from exc
    elif args.command == "answer":
        answer(args.checkpoint, args.folder, args.prompt, args.length)
    elif args.command == "bundle":
        bundle(args.checkpoint, args.folder, args.out)
    elif args.command == "expand":
        expand(args.folder, args.out)
    elif args.command == "verify":
        m = verify(args.folder)
        print(f"Verified {len(m['records'])} records, {m['weight_bytes']} weight bytes with base")
    else:
        p.error("choose a command or --self-test")


if __name__ == "__main__":
    main()
