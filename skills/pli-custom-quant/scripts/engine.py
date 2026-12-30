# SPDX-License-Identifier: Apache-2.0
"""What a running server makes of a quant: does it read the file as it was meant, are its answers still right, and how fast is it? By OpenAI's interface as vLLM serves it, each
server as NAME=http://HOST:PORT.

    engine loss  --texts test.safetensors --judged WORK/judged ours=http://localhost:8001
                 the loss on the real next word at the judge's own places, beside what the judge found for the quant of that name
    engine sums  --questions sums.jsonl original=http://localhost:8003 ours=http://localhost:8001
                 school sums with one right answer, every server the same ones, each word the likeliest; which were right here and wrong with the first named. A line each,
                 {"question", "answer"}, the number at its end: https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl (MIT)
    engine speed --texts test.safetensors theirs=http://localhost:8002 ours=http://localhost:8001
                 the servers in turn, lap by lap, so that what others do on the card falls on all alike. The first named is the yardstick.
                 Two that do not fit on the card together: one after the other, theirs, ours, ours, theirs. Each start gets a file of its own, --out FILE, and the last
                 command ends with --beside and the files of the others

Servers side by side on one card: each gets the same room for its chats (vLLM: --kv-cache-memory-bytes, with a small --gpu-memory-utilization beside it) and no cache of
prompts (--no-enable-prefix-caching).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPResponse
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np
from numpy.typing import NDArray


def opened(server: str, path: str, body: dict[str, Any] | None = None) -> HTTPResponse:
    request = urllib.request.Request(server.rstrip("/") + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    try:
        answer: HTTPResponse = urllib.request.urlopen(request, timeout=1800)
    except urllib.error.HTTPError as e:
        raise ValueError(f"{request.full_url} says {e.code}: {e.read().decode(errors='replace')[:1000]}") from e
    return answer


def ask(server: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    with opened(server, path, body) as answer:
        got: dict[str, Any] = json.loads(answer.read())
    return got


@dataclass(frozen=True)
class Server:
    name: str
    url: str
    model: str

    @classmethod
    def at(cls, words: str) -> Server:
        name, mark, url = words.partition("=")
        if not mark:
            raise ValueError(f"{words}: a server is given as NAME=http://HOST:PORT")
        return cls(name, url, ask(url, "/v1/models")["data"][0]["id"])

    def losses(self, words: list[int]) -> NDArray[np.double]:
        """At every place the loss on the word that follows; the last place has none."""
        said = ask(self.url, "/v1/completions", {"model": self.model, "prompt": words, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})["choices"][0]["prompt_logprobs"]
        return np.array([-said[at][str(words[at])]["logprob"] for at in range(1, len(words))] + [np.nan])

    def write(self, words: list[int], count: int) -> tuple[float, float, float]:
        """`count` words after a prompt: when it was asked, when the first came, when the last."""
        body = {"model": self.model, "prompt": words, "max_tokens": count, "min_tokens": count, "ignore_eos": True, "temperature": 0, "stream": True}
        asked = time.perf_counter()
        with opened(self.url, "/v1/completions", body) as answer:
            came = [time.perf_counter() for line in answer if line.startswith(b"data: {")]
        return asked, came[0], came[-1]


def loss(o: argparse.Namespace) -> None:
    from judge import Texts

    texts = Texts(o.texts)
    kinds = [*dict.fromkeys(texts.kinds), "all"]
    for server in map(Server.at, o.servers):
        with ThreadPoolExecutor(o.chats) as pool:
            got = np.stack(list(pool.map(server.losses, texts.tokens.tolist())))
        got[~texts.counted] = np.nan
        by_kind = {kind: float(np.nanmean(got[[kind in (k, "all") for k in texts.kinds]])) for kind in kinds}
        print(f"{server.name}: loss {by_kind['all']:.4f} by the engine over {int(np.isfinite(got).sum())} places; " + ", ".join(f"{kind} {by_kind[kind]:.4f}" for kind in kinds[:-1]))
        if o.judged:
            judged = np.load(o.judged / o.texts.stem / f"{server.name}.npz")["loss"]
            judged[~texts.counted] = np.nan
            some = texts.counted[:, :-1].any(1)
            off = np.nanmean(got[some], 1) - np.nanmean(judged[some], 1)
            print(f"{server.name}: loss {np.nanmean(judged):.4f} by the judge, {np.nanmean(got) - np.nanmean(judged):+.4f} by the engine; of single texts at most {off[np.abs(off).argmax()]:+.4f}")


def number(text: str) -> float | None:
    """The last number in a text."""
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(found[-1].replace(",", "")) if found else None


def by_chance(one: int, other: int) -> float:
    """How often a fair coin parts `one` + `other` throws at least so unevenly."""
    n = one + other
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(one, other) + 1)) / 2**n)


def sums(o: argparse.Namespace) -> None:
    asked = [json.loads(line) for line in o.questions.read_text().split("\n") if line][: o.first]
    want = [number(one["answer"]) for one in asked]
    first: list[bool] = []
    for server in map(Server.at, o.servers):
        def said(one: dict[str, str]) -> dict[str, Any]:
            words = [{"role": "user", "content": one["question"] + "\nReason step by step. End with: The answer is NUMBER."}]
            body = {"model": server.model, "messages": words, "max_tokens": o.length, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
            got: dict[str, Any] = ask(server.url, "/v1/chat/completions", body)["choices"][0]
            return got

        with ThreadPoolExecutor(o.chats) as pool:
            answers = list(pool.map(said, asked))
        right = [number(one["message"]["content"] or "") == is_ for one, is_ in zip(answers, want)]
        cut = sum(one["finish_reason"] == "length" for one in answers)
        beside = ""
        if first:
            won, lost = (sum(a and not b for a, b in zip(*pair)) for pair in ((right, first), (first, right)))
            p = by_chance(won, lost)
            beside = f"; {won} right that the first had wrong, {lost} the other way: " + ("no difference seen" if p > 0.05 else "a difference") + f" (by chance {100 * p:.0f} times in 100)"
        first = first or right
        print(f"{server.name}: {sum(right)} of {len(asked)} right, {cut} cut off{beside}", flush=True)


@dataclass(frozen=True)
class Work:
    chats: int
    given: int
    said: int

    def __str__(self) -> str:
        return f"{self.given} words read" if self.said == 1 else f"{self.chats} chat{'s' * (self.chats > 1)}, {self.said} words each"

    def lap(self, server: Server, prompt: Callable[[int], list[int]]) -> float:
        """Words a second: written, after the first of each chat; or read, until the first is written."""
        with ThreadPoolExecutor(self.chats) as pool:
            times = np.array(list(pool.map(lambda chat: server.write(prompt(chat), self.said), range(self.chats))))
        asked, first, last = times.T
        return float(self.chats * (self.said - 1) / (last.max() - first.min()) if self.said > 1 else self.chats * self.given / (first.max() - asked.min()))


Laps = dict[str, dict[str, list[float]]]  # of every work and server


def over_starts(runs: list[Laps]) -> list[str]:
    """Servers that ran one after the other: each start by its median. Two starts of the same one differ too, and a change that is no larger than that is none. The first of the
    first run is the yardstick."""
    out = []
    for work in runs[0]:
        starts: dict[str, list[float]] = {}
        for run in runs:
            for name, laps in run[work].items():
                starts.setdefault(name, []).append(median(laps))
        first = next(iter(starts))
        for name, some in starts.items():
            change = 100 * (fmean(some) / fmean(starts[first]) - 1)
            apart = max(100 * (max(one) / min(one) - 1) for one in (some, starts[first]))
            sure = ("one start of each: how far two of the same lie apart is not known" if len(some) == len(starts[first]) == 1 else
                    f"{'INCONCLUSIVE: ' if apart >= abs(change) else ''}starts of the same server lie up to {apart:.1f} % apart")
            out.append(f"{work:26} {name:16} {', '.join(f'{one:.1f}' for one in some)} words a second" + (f"; against {first} {change:+.1f} %, {sure}" if name != first else ""))
    return out


def speed(o: argparse.Namespace) -> None:
    from judge import Texts

    words = Texts(o.texts).tokens.flatten().tolist()
    servers = [Server.at(one) for one in o.servers]
    works = (Work(1, 128, 256), Work(16, 128, 128), Work(1, o.read, 1))
    before: list[Laps] = [json.loads(path.read_text()) for path in o.beside]
    if any(list(run) != list(map(str, works)) for run in before):
        raise ValueError("--beside: those servers read or wrote another number of words; the same --read for all")
    told: Laps = {}
    for number, work in enumerate(works):
        rows: dict[str, list[float]] = {server.name: [] for server in servers}
        for lap in range(-1, o.laps):  # the first only warms up
            for server in servers if lap % 2 else reversed(servers):
                begin = lambda chat: (331 * number + 1009 * (chat + work.chats * (lap + 1))) % (len(words) - work.given)  # the same for all servers, never the same twice
                rate = work.lap(server, lambda chat: words[begin(chat) : begin(chat) + work.given])
                if lap >= 0:
                    rows[server.name].append(rate)
        told[str(work)] = rows
        for server in servers:
            mine, first = rows[server.name], rows[servers[0].name]
            against = [100 * (a / b - 1) for a, b in zip(mine, first)]
            beside = f"; against {servers[0].name}, lap by lap, {median(against):+.1f} % ({min(against):+.1f} to {max(against):+.1f})" if server is not servers[0] else ""
            print(f"{work!s:26} {server.name:16} {median(mine):8.1f} words a second ({min(mine):.1f} to {max(mine):.1f}){beside}", flush=True)
    if o.out:
        o.out.write_text(json.dumps(told, indent=1))
    if before:
        print("\nOver all starts, each by its median:", *over_starts([*before, told]), sep="\n")


def add(sub: Any) -> None:
    p = sub.add_parser("engine", help="what a running server makes of a quant: loss, right answers, speed", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_subparsers(dest="what", required=True)
    a, b, c = what.add_parser("loss"), what.add_parser("speed"), what.add_parser("sums")
    for one in (a, b, c):
        one.add_argument("servers", nargs="+", metavar="NAME=URL")
    for one in (a, b):
        one.add_argument("--texts", type=Path, required=True, help="the set the judge has used")
    a.add_argument("--judged", type=Path, help="the folder `judged` of trials")
    a.add_argument("--chats", type=int, default=1, help="texts at once; for each the server holds the scores of all words at all places, 0.6 GB for 1,000 places and 150,000 words")
    a.set_defaults(run=loss)
    b.add_argument("--laps", type=int, default=5)
    b.add_argument("--read", type=int, default=3000, help="words of the long text")
    b.add_argument("--out", type=Path, help="every lap, in a file")
    b.add_argument("--beside", type=Path, nargs="+", default=[], help="such files of servers that ran before, alone")
    b.set_defaults(run=speed)
    c.add_argument("--questions", type=Path, required=True)
    c.add_argument("--first", type=int, help="only so many of them; 400 tell large differences alone")
    c.add_argument("--length", type=int, default=512, help="the longest answer in words")
    c.add_argument("--chats", type=int, default=16, help="questions at once")
    c.set_defaults(run=sums)
