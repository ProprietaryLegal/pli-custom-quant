# SPDX-License-Identifier: Apache-2.0
"""How far a quant's answers are from the original's. At every counted place of a set of texts: the divergence of the two chances of the next word (KL in nats, the original
first), whether both put the same word first, whether they differ where the original was sure (a nat ahead), and the loss on the word that stands there.

    judge original --model ORIGINAL --texts SET --out OUT                    once for each set of texts
    judge trial    --model ORIGINAL --texts SET --out OUT --quant PLAIN SPOILED     can this judge see? the original again must give 0, the spoiled quant must be farther
    judge quant    --model ORIGINAL --texts SET --out OUT --name NAME --quant FOLDER [--rule rule.json]
    judge compare  --texts SET --out OUT --pair FIRST SECOND                  is the second closer than the first?

With --learnt FIT, the texts a quant learnt from, 16 of them are judged in the same walk, every kind in turn: what is won there and not on SET is learnt by heart.
FOLDER is a whole checkpoint, plain or in NVFP4, MXFP4 or FP8, or what `make` wrote. Weights alone are judged: scales for activations in a checkpoint are not applied.
Borders are those of 95 % when whole texts are drawn anew.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file
from torch import Tensor

from checkpoint import HEAD, is_tied
from quality import METRICS, Groups, judge_report, parse_rule, summarize
from texts import apart, in_turn
from walk import Checkpoint, Over, Source, Walk

Got = dict[str, NDArray[Any]]
LEARNT = 16  # texts learnt from: with so many what is known by heart is told to within a fifth


class Texts:
    def __init__(self, path: Path, few: int | None = None):
        held = load_file(path)
        self.tokens: Tensor = held["tokens"].long()
        self.counted: NDArray[np.bool_] = held["counted"].bool().numpy()
        told = json.loads(path.with_suffix(".json").read_text())
        self.kinds: list[str] = told["kinds"]
        self.own: set[str] = set(told.get("own", ["answers"]))  # the kinds that are the model's own answers; older sets do not name them: they have one, so called
        if not len(self.kinds) == len(self.tokens) == len(self.counted):
            raise ValueError(f"{path}: kinds and texts disagree")
        if few:
            turn = in_turn(self.kinds, few)
            self.tokens, self.counted, self.kinds = self.tokens[turn], self.counted[turn], [self.kinds[i] for i in turn]


class Headed:
    """A quant whose head is its table of words, for an original that was given a head of its own."""

    def __init__(self, made: Source, head: str):
        (self.table,) = [name for name in made.names if name.endswith("embed_tokens.weight")]
        self.made, self.head, self.names = made, head, [*made.names, head]

    def tensor(self, name: str) -> Tensor:
        return self.made.tensor(self.table if name == self.head else name)


def source_of(folder: Path, original: Source) -> Source:
    made = Checkpoint(folder)
    if (folder / "made.json").exists():
        return Over(made, original)
    if not (folder / "config.json").exists():
        raise ValueError(f"{folder} is neither a checkpoint nor finished by make")
    heads = [name for name in original.names if name.endswith(HEAD) and name not in made.names]
    return Headed(made, heads[0]) if heads and is_tied(json.loads((folder / "config.json").read_text())) else made


def read(walk: Walk, sets: list[Texts], rows: int) -> list[Tensor]:
    """What stands behind the last layer, for every place of every set: [texts, length, wide] on the host. The weights are read once."""
    walk.prove(sets[0].tokens)
    calls = [walk.begin(one.tokens, rows) for one in sets]
    for number in range(len(walk.layers)):
        walk.forward(number, [call for some in calls for call in some])
    return [torch.cat([call.hidden for call in some]) for some in calls]


@torch.no_grad()
def distance(a: Walk, of_a: Tensor, b: Walk, of_b: Tensor, texts: Texts) -> Got:
    """Losses are those of the word that follows; the last place of a text has none (NaN)."""
    n, length, _ = of_a.shape
    follows = torch.cat((texts.tokens[:, 1:], torch.full((n, 1), -1)), 1)
    out = {key: torch.full((n, length), torch.nan, dtype=torch.double) for key in ("kl", "same", "clear", "loss", "loss_original")}
    at_once = max(1, (1 << 23) // a.head.weight.shape[0])
    for text in range(n):
        for start in range(0, length, at_once):
            here = slice(start, start + at_once)
            x, y = (walk.scores(hidden[text, here]).double().log_softmax(-1) for walk, hidden in ((a, of_a), (b, of_b)))
            top, first = x.topk(2, -1), y.argmax(-1)
            word = follows[text, here].to(x.device)
            same = top.indices[:, 0] == first
            found = {"kl": (x.exp() * (x - y)).sum(-1), "same": same, "clear": ~same & (top.values[:, 0] - top.values[:, 1] >= 1),
                     **{key: torch.where(word >= 0, -z.gather(1, word.clamp(min=0)[:, None])[:, 0], torch.nan) for key, z in (("loss", y), ("loss_original", x))}}
            for key, value in found.items():
                out[key][text, here] = value.double().cpu()
    return {key: value.numpy() for key, value in out.items()}


def means(got: Got, texts: Texts) -> dict[int, list[float]]:
    """Of every text that has counted places: agreement, clear misses and KL, in the order of quality.METRICS."""
    return {i: [float(got[key][i][counts].mean()) for key in ("same", "clear", "kl")] for i, counts in enumerate(texts.counted) if counts.any()}


def report(got: Got, again: Got | None, texts: Texts) -> dict[str, Any]:
    ours, floor = means(got, texts), means(again, texts) if again else {}
    groups: Groups = {}
    for i, three in ours.items():
        row = [float(texts.counted[i].sum()), *three, *floor.get(i, [1.0, 0.0, 0.0])]
        for kind in (texts.kinds[i], "all"):
            groups.setdefault(kind, []).append(row)
    out: dict[str, Any] = dict(summarize(groups))
    for kind, row in out["by_kind"].items():
        here = np.array([kind in (k, "all") for k in texts.kinds])[:, None] & texts.counted
        row |= {"kl_p99": float(np.quantile(got["kl"][here], 0.99)), "loss": float(np.nanmean(got["loss"][here])), "loss_original": float(np.nanmean(got["loss_original"][here]))}
    if again is None:
        del out["floor"], out["delta"]
    return out


def show(name: str, by_kind: dict[str, dict[str, Any]]) -> None:
    for kind, r in by_kind.items():
        low, high = r["ci95"]["kl"] if r["ci95"] else (float("nan"),) * 2
        print(f"{name:20} {kind:12} KL {r['kl']:.5f} ({low:.5f} to {high:.5f})  worst hundredth from {r['kl_p99']:.3f}  same first word {100 * r['agreement']:.2f} %  "
              f"clear misses {100 * r['clear_miss']:.2f} %  loss {r['loss']:.4f} (original {r['loss_original']:.4f})  {r['texts']} texts")


PUBLIC, OWN = "public text", "own answers"


def parts(texts: Texts) -> tuple[list[str], list[str]]:
    """The kinds of a set, and the two halves a claim rests on: all that others wrote, all the model's own answers. A kind that is alone in its half is not named twice."""
    kinds = list(dict.fromkeys(texts.kinds))
    halves = {PUBLIC: [kind for kind in kinds if kind not in texts.own], OWN: [kind for kind in kinds if kind in texts.own]}
    return ([kind for half in halves.values() if len(half) > 1 for kind in half], list(halves)) if all(halves.values()) else (kinds, [])


def rows_of(texts: Texts, kind: str) -> NDArray[np.bool_]:
    return np.array([kind in (k, "all") or kind == PUBLIC and k not in texts.own or kind == OWN and k in texts.own for k in texts.kinds])


def between(a: Got, b: Got, texts: Texts, kind: str, laps: int = 4000) -> tuple[float, float, float]:
    """The change of the mean KL from `a` to `b` as a share of `a`, with its borders."""
    rows = rows_of(texts, kind)
    x, y = ((one["kl"][rows] * texts.counted[rows]).sum(1) for one in (a, b))
    pick = np.random.default_rng(1).integers(0, len(x), (laps, len(x)))
    with np.errstate(divide="ignore", invalid="ignore"):
        low, high = np.quantile(y[pick].sum(1) / x[pick].sum(1) - 1, (0.025, 0.975))
    return float(y.sum() / x.sum() - 1), float(low), float(high)


def enough(low: float, high: float, texts: int, share: float = 0.01) -> tuple[float, int]:
    """From the borders of one comparison: the smallest change that so many texts would tell four times in five, and how many texts it would take to tell a change of `share`."""
    scatter = (high - low) / (2 * 1.96)
    least = (1.96 + 0.84) * scatter  # both borders beyond zero, with four chances in five
    return least, max(1, math.ceil(texts * (least / share) ** 2))


def by_heart(first: tuple[float, float], second: tuple[float, float]) -> float:
    """From the KL of two quants on new texts and on texts the second learnt from: what it leaves of the first one's on the new, over what it leaves on the others. 1: nothing by heart."""
    return second[0] / first[0] / (second[1] / first[1])


def verdict(low: float, high: float) -> str:
    return "closer" if high < 0 else "farther" if low > 0 else "INCONCLUSIVE"


def got_of(folder: Path, name: str) -> Got:
    return dict(np.load(folder / f"{name}.npz"))


def run(o: argparse.Namespace) -> None:
    if o.learnt:
        apart(o.learnt, o.texts)
    texts, learnt = Texts(o.texts), Texts(o.learnt, LEARNT) if o.learnt else None
    folder = o.out / o.texts.stem
    heart = folder / "learnt"
    (heart if learnt else folder).mkdir(parents=True, exist_ok=True)
    if o.what == "compare":
        if not o.pair:
            raise ValueError("judge compare needs --pair with two names judged before")
        first, second = (got_of(folder, name) for name in o.pair)
        for kind in (*(kind for part in parts(texts) for kind in part), "all"):
            share, low, high = between(first, second, texts, kind)
            print(f"{kind:12} KL of {o.pair[1]} against {o.pair[0]}: {100 * share:+.1f} % ({100 * low:+.1f} to {100 * high:+.1f}), {verdict(low, high)}")
        least, many = enough(low, high, len(texts.kinds))
        print(f"These {len(texts.kinds)} texts tell two such quants apart from {100 * least:.1f} % up. For 1 % it would take about {many}.")
        if learnt:
            pair = [got_of(heart, name) for name in o.pair]
            share, low, high = between(pair[0], pair[1], learnt, "all")
            known = by_heart(*((float(new["kl"][texts.counted].mean()), float(old["kl"][learnt.counted].mean())) for new, old in zip((first, second), pair)))
            print(f"On {len(learnt.kinds)} of the texts learnt from: {100 * share:+.1f} % ({100 * low:+.1f} to {100 * high:+.1f}). By heart: {known:.1f}")
        return
    if o.model is None:
        raise ValueError(f"judge {o.what} needs --model")
    source = Checkpoint(o.model)
    original = Walk(o.model, source, o.device, o.fast)
    sets = [texts, learnt] if learnt else [texts]
    if o.what == "original":
        save_file(dict(zip(("last", "learnt"), read(original, sets, o.rows))), folder / "original.safetensors")
        print("saved", folder / "original.safetensors")
        return
    held = load_file(folder / "original.safetensors")
    if learnt and "learnt" not in held:
        raise ValueError(f"{folder}/original.safetensors was made without --learnt: run judge original again, with it")

    def judged(name: str, quant: Source | None) -> Got:
        """Against the original; `None` is the original once more."""
        other = original if quant is None else Walk(o.model, quant, o.device, o.fast)
        seen = read(other, sets, o.rows)
        got = distance(original, held["last"], other, seen[0], texts)
        np.savez(folder / f"{name}.npz", **got)  # type: ignore[arg-type]
        if learnt:
            np.savez(heart / f"{name}.npz", **distance(original, held["learnt"], other, seen[1], learnt))  # type: ignore[arg-type]
        return got

    if o.what == "trial":
        if len(o.quant) != (1 if o.name else 2):
            raise ValueError("judge trial needs --quant with two folders, made by the rules plain and spoiled; or --name, under which the plain one was judged before, and --quant with the other")
        again = judged("repeat", None)
        worst = float(again["kl"][texts.counted].max())
        plain = got_of(folder, o.name) if o.name else judged("plain", source_of(o.quant[0], source))
        bad = judged("spoiled", source_of(o.quant[-1], source))
        for name, got in (("original again", again), ("plain", plain), ("spoiled", bad)):
            show(name, report(got, None, texts)["by_kind"])
        share, low, high = between(plain, bad, texts, "all")
        sees = verdict(low, high) == "farther" and worst < 0.01 * float(plain["kl"][texts.counted].mean())
        print(f"original again: KL at most {worst:.2g} at any place. Spoiled against plain: {100 * share:+.1f} % ({100 * low:+.1f} to {100 * high:+.1f}). The judge {'SEES' if sees else 'DOES NOT SEE'}")
        if not sees:
            raise SystemExit(3)
        return
    if len(o.quant) != 1 or not o.name:
        raise ValueError("judge quant needs --name and one folder with --quant")
    got = judged(o.name, source_of(o.quant[0], source))
    tried = got_of(folder, "repeat") if (folder / "repeat.npz").exists() else None
    told = report(got, tried, texts)
    show(o.name, told["by_kind"])
    if learnt:
        told["learnt"] = report(got_of(heart, o.name), None, learnt)["by_kind"]["all"]
        show(o.name, {"learnt from": told["learnt"]})
    status = 0
    if o.rule:
        rule = parse_rule(o.rule.read_bytes())
        if tried is None:
            told |= {"verdict": "inconclusive", "issues": ["this judge has not been tried: run judge trial"]}
        else:
            by_kind, floor, delta = ({k: row for k, row in told[key].items() if k != "all"} for key in ("by_kind", "floor", "delta"))
            told["verdict"], told["issues"] = judge_report({"by_kind": by_kind, "floor": floor, "delta": delta}, rule)
        print(told["verdict"].upper(), "; ".join(told["issues"]))
        status = {"pass": 0, "fail": 1, "inconclusive": 3}[told["verdict"]]
    (folder / f"{o.name}.json").write_text(json.dumps({"quant": str(o.quant[0]), "fast": o.fast, "metrics": METRICS, **told}, indent=1))
    raise SystemExit(status)


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("judge", help="how far a quant's answers are from the original's", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("original", "trial", "quant", "compare"))
    common(p)
    next(a for a in p._actions if a.dest == "model").required = False
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--learnt", type=Path, help=f"the set the quants learnt from; {LEARNT} of its texts are judged as well")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name")
    p.add_argument("--quant", type=Path, nargs="*", default=[])
    p.add_argument("--pair", nargs=2, metavar=("FIRST", "SECOND"), help="for compare: two names judged before")
    p.add_argument("--rule", type=Path, help="limits, as templates/rule.json")
    p.set_defaults(run=run)
