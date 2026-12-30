# SPDX-License-Identifier: Apache-2.0
"""A list of quants, each made, judged and compared, one after another; what was expected of each stands beside what came out.

    trials PLAN.json              does what is still open; every open step is tried once
    trials PLAN.json --show       how it stands: ended, runs, silent, dead, failed, waits
    trials PLAN.json --at NAME    where several machines share the work: only what the plan gives to that place

PLAN.json (templates/trials.json is one to begin with; paths are read from its own folder):

    "model", "fit", "test"    the original and two sets made by texts; "aside", the third, by which a "gauged" quant finds its damping
    "work"                    a folder for all that comes out: squares, quants, judged, steps, BOOK.md
    "options"                 for "all" steps, for "prices", "make" and "judge", written as on a command line
    "against"                 the quant the others are held against, "plain" if nothing else is said
    "quants"                  a list: "name"; "make", its options, or "folder", a finished quant; "expect": [-40, -20], percent of KL against the other, and "why".
                              "make": "gauged" takes the rule and the damping that gauge finds, other options may follow the word.
                              "prices": options for squares of its own, where they are what is tried: "--first 24", "--borrow 1024"
    "places"                  by name: what each "does" of prices, make and judge, whatever is different there, and "copy", a folder on its own disk to judge from

`plain` and `spoiled` are always made: with them the judge is tried first. A step has ended only when its program said so with exit code 0; what needs a failed step is not begun.
A step that says nothing for five minutes, and five times as long as ever before, is asked where it stands; the answer is in its log.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from judge import Texts, between, by_heart, enough, got_of, parts, verdict
from several import tied
from texts import apart

KINDS = ("prices", "make", "judge")
GAUGED = "gauged"
SILENT, BEAT, GONE = 300.0, 10.0, 120.0  # seconds: quiet for so long is worth a question; a step's runner shows a sign of life; without one it is gone
HEART = 2.0  # so much by heart asks for more texts


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the plan


@dataclass(frozen=True)
class Hope:
    """The change of KL that somebody wrote down before the run, in percent of the other quant's."""

    against: str
    low: float
    high: float
    why: str


@dataclass(frozen=True)
class Quant:
    name: str
    source: str | Path  # the options for make, or the folder of a finished quant
    against: str
    hope: Hope | None
    prices: str = ""  # options for squares of its own; without any it is rounded by those of the list

    @property
    def squares(self) -> str:
        return "-".join(["squares", *re.findall(r"[\w.]+", self.prices)])

    @property
    def gauged(self) -> bool:
        return isinstance(self.source, str) and self.source.split()[:1] == [GAUGED]

    def words(self, place: Place) -> list[str]:
        """The options for make, with what the gauge took where the plan leaves it to the gauge."""
        words = shlex.split(str(self.source))
        return shlex.split(json.loads((place.work / "gauge.json").read_text())["take"]) + words[1:] if self.gauged else words


@dataclass(frozen=True)
class Place:
    """The plan as one machine sees it."""

    name: str
    does: tuple[str, ...]
    model: Path
    fit: Path
    test: Path
    aside: Path | None
    work: Path
    copy: Path | None
    options: dict[str, list[str]]

    def words(self, kind: str) -> list[str]:
        return self.options["all"] + self.options[kind]

    def learnt(self, prices: str = "") -> list[str]:
        """For the judge: the texts learnt from. None where only the first of them were read: it would take others."""
        return [] if "--first" in self.words("prices") + shlex.split(prices) else ["--learnt", str(self.fit)]


@dataclass(frozen=True)
class Plan:
    path: Path
    quants: tuple[Quant, ...]
    places: tuple[Place, ...]

    @classmethod
    def read(cls, path: Path) -> Plan:
        raw = json.loads(path.read_text())
        at = lambda text: Path(os.path.normpath(path.resolve().parent / Path(text).expanduser()))
        known = {"model", "fit", "test", "aside", "work", "options", "against", "quants", "places"}
        if odd := raw.keys() - known:
            raise ValueError(f"{path}: {', '.join(sorted(odd))} means nothing here; a plan has {', '.join(sorted(known))}")

        def place(name: str, own: dict[str, Any]) -> Place:
            got = raw | own
            options = {kind: shlex.split({**raw.get("options", {}), **own.get("options", {})}.get(kind, "")) for kind in ("all", *KINDS)}
            does = tuple(own.get("does", KINDS))
            if not set(does) <= set(KINDS):
                raise ValueError(f"{path}: {name} does {does}; a place does {', '.join(KINDS)}")
            maybe = lambda key: at(got[key]) if key in got else None
            return Place(name, does, at(got["model"]), at(got["fit"]), at(got["test"]), maybe("aside"), at(got["work"]), maybe("copy"), options)

        quants = []
        for one in raw["quants"]:
            against = one.get("against", raw.get("against", "plain"))
            if ("make" in one) == ("folder" in one):
                raise ValueError(f"{path}: {one['name']} needs `make`, its options, or `folder`, a finished quant: one of the two")
            hope = Hope(against, float(one["expect"][0]), float(one["expect"][1]), one.get("why", "")) if one.get("expect") else None
            quants.append(Quant(one["name"], one["make"] if "make" in one else at(one["folder"]), against, hope, one.get("prices", "")))
        names = [one.name for one in quants]
        for rule in ("spoiled", "plain"):
            if rule not in names:
                quants.insert(0, Quant(rule, f"--rule {rule}", "plain", None))
        every = {one.name for one in quants}
        if len(every) < len(quants) or (lost := {one.against for one in quants} - every):
            raise ValueError(f"{path}: every quant has a name of its own, and is held against one of the list" + (f"; {', '.join(sorted(lost))} is not in it" if len(every) == len(quants) else ""))
        if len({one.squares for one in quants}) < len({one.prices for one in quants}):
            raise ValueError(f"{path}: two quants want squares by options that differ only in their marks; write them alike")
        places = tuple(place(name, own) for name, own in raw.get("places", {"here": {}}).items())
        if any(one.gauged for one in quants) and any(one.aside is None for one in places):
            raise ValueError(f"{path}: a gauged quant needs `aside`, the set of `texts rows --split aside`")
        return cls(path, tuple(quants), places)


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------- the steps


@dataclass(frozen=True)
class Step:
    name: str
    kind: str
    needs: tuple[str, ...]
    words: Callable[[Place], list[str]]
    quant: Quant | None = None


def only(words: list[str], *names: str) -> list[str]:
    """Those options, with their values, that another program knows as well."""
    return [word for i, word in enumerate(words) if word in names or i and words[i - 1] in names]


def steps_of(plan: Plan) -> list[Step]:
    judge = lambda what, *more: lambda at: ["judge", what, "--model", str(at.model), "--texts", str(at.test), "--out", str(at.work / "judged"), *at.words("judge"), *more]
    made = lambda name: lambda at: str(at.work / "quants" / name)
    squares = lambda at, quant=None: ["--model", str(at.model), "--squares", str(at.work / (quant.squares if quant else "squares"))]

    def price(folder: str, options: str) -> Step:
        return Step(folder.replace("squares", "prices", 1).replace("-", " ", 1), "prices", (),
                    lambda at: ["prices", "--model", str(at.model), "--texts", str(at.fit), "--out", str(at.work / folder), *at.words("prices"), *shlex.split(options)])

    prices = {"squares": price("squares", "")}
    out = [prices["squares"], Step("original", "judge", (), lambda at: judge("original")(at) + at.learnt())]
    gauging = [Step("aside", "prices", (), lambda at: ["prices", "--model", str(at.model), "--texts", str(at.aside), "--few", "--out", str(at.work / "aside"), *at.words("prices")]),
               Step("gauge", "make", ("prices", "aside"), lambda at: ["gauge", *squares(at), "--other", str(at.work / "aside"), "--out", str(at.work / "gauge.json"), *at.options["all"],
                                                                      *only(at.options["make"], "--device", "--memory", "--program", "--borrow")])]

    def make(quant: Quant) -> Step:
        by = prices.setdefault(quant.squares, price(quant.squares, quant.prices))
        return Step(f"make {quant.name}", "make", (by.name, "gauge") if quant.gauged else (by.name,),
                    lambda at: ["make", *squares(at, quant), "--out", made(quant.name)(at), *at.words("make"), *quant.words(at)], quant)

    where = {one.name: (lambda path: lambda at: str(path))(one.source) if isinstance(one.source, Path) else made(one.name) for one in plan.quants}
    first = [one for one in plan.quants if one.name in ("plain", "spoiled")]
    makes = {one.name: make(one) for one in plan.quants if isinstance(one.source, str)}
    out += [makes[one.name] for one in first if one.name in makes]
    makers = lambda name: (makes[name].name,) if name in makes else ()

    def judging(quant: Quant, after: str) -> Step:
        return Step(f"judge {quant.name}", "judge", (after, *makers(quant.name)),
                    lambda at: judge("quant", "--name", quant.name)(at) + at.learnt(quant.prices) + ["--quant", where[quant.name](at)], quant)

    out += [judging(one, "original") for one in first if one.name == "plain"]
    out.append(Step("trial", "judge", ("judge plain", *makers("spoiled")), lambda at: judge("trial", "--name", "plain")(at) + ["--quant", where["spoiled"](at)]))
    for one in plan.quants:
        if one.gauged and gauging[0] not in out:
            out += gauging
        if one.name in makes and prices[one.squares] not in out:
            out.append(prices[one.squares])
        if one not in first:
            out += [*([makes[one.name]] if one.name in makes else []), judging(one, "trial")]
    return out


@dataclass(frozen=True)
class Waits:
    text: str = "waits"


@dataclass(frozen=True)
class Runs:
    host: str
    began: float
    quiet: float  # seconds since its last word
    asked: bool

    @property
    def text(self) -> str:
        return f"runs on {self.host} since {clock(self.began)}, last word {self.quiet:.0f} s ago" + (": SILENT, where it stands is in its log" if self.asked else "")


@dataclass(frozen=True)
class Ended:
    seconds: float
    said: str

    @property
    def text(self) -> str:
        return f"ended after {self.seconds:.0f} s"


@dataclass(frozen=True)
class Failed:
    code: int
    said: str

    @property
    def text(self) -> str:
        return f"FAILED with {self.code}: {self.said}"


@dataclass(frozen=True)
class Dead:
    host: str
    said: str

    @property
    def text(self) -> str:
        return f"DEAD: ended on {self.host} without a word; the last was: {self.said}"


State = Waits | Runs | Ended | Failed | Dead


def clock(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).strftime("%H:%M:%S UTC")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Desk:
    """The steps' files in WORK/steps. A step is taken by making its file, which only one can do."""

    work: Path
    folder: Path = field(init=False)

    def __post_init__(self) -> None:
        self.folder = self.work / "steps"
        self.folder.mkdir(parents=True, exist_ok=True)

    def file(self, step: str) -> Path:
        return self.folder / f"{step.replace(' ', '-')}.json"

    def log(self, step: str) -> Path:
        return self.file(step).with_suffix(".log")

    def last(self, step: str) -> str:
        lines = self.log(step).read_text(errors="replace").splitlines() if self.log(step).exists() else []
        return next((line.strip()[:300] for line in reversed(lines) if line.strip()), "nothing")

    def result(self, step: Step) -> str:
        """The one line that tells what came of a step: the error if there is one, for a judged quant the line of all texts, else the last."""
        head = f"{step.name.removeprefix('judge ')} "
        lines = self.log(step.name).read_text(errors="replace").splitlines()
        error = next((line[:300] for line in reversed(lines) if re.match(r"(\[rank\d+\]: )?[\w.]+(Error|Exception|Interrupt)\b", line)), None)
        judged = [" ".join(line.split()) for line in lines if step.name.startswith("judge ") and line.startswith(head) and line[len(head) :].split()[0] == "all"]
        return judged[0] if judged else error or self.last(step.name)

    def held(self, step: str) -> dict[str, Any] | None:
        try:
            got: dict[str, Any] = json.loads(self.file(step).read_text())
        except FileNotFoundError:
            return None
        return got

    def state(self, step: str) -> State:
        got = self.held(step)
        if got is None:
            return Waits()
        if "code" in got:
            return Ended(got["ended"] - got["began"], got["said"]) if got["code"] == 0 else Failed(got["code"], got["said"])
        now = time.time()
        gone = now - self.file(step).stat().st_mtime > GONE or got["host"] == socket.gethostname() and not alive(got["runner"])
        if gone:
            return Dead(got["host"], self.last(step))
        return Runs(got["host"], got["began"], max(0.0, now - max(got["began"], self.log(step).stat().st_mtime if self.log(step).exists() else 0)), "asked" in got)

    def take(self, step: Step, place: Place) -> bool:
        """What is expected is written down here, before the program begins: a later change of the plan does not change it."""
        hope = step.quant.hope if step.quant else None
        told = {"place": place.name, "host": socket.gethostname(), "runner": os.getpid(), "began": time.time(), "expect": None if hope is None else vars(hope)}
        try:
            with os.fdopen(os.open(self.file(step.name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as file:
                json.dump(told, file)
        except FileExistsError:
            return False
        return True

    def note(self, step: str, **more: Any) -> None:
        """Written beside and moved over, so that nobody reads half a file."""
        beside = self.file(step).with_suffix(".new")
        beside.write_text(json.dumps((self.held(step) or {}) | more))
        beside.replace(self.file(step))

    def drop(self, step: str) -> None:
        self.file(step).unlink()


def lasts(command: list[str], step: str, desk: Desk, log: IO[str]) -> int:
    """A program from its start to its end, its words in the log; its exit code. Meanwhile the step's file shows that somebody is at it, and one that has grown silent is asked."""
    worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"REQUANT_TOLD": str(desk.file(step).with_suffix(".told"))}, preexec_fn=tied)
    asks = command[0] == sys.executable  # only our own programs know how to answer
    try:
        begin = time.time()
        size, spoke, beat, longest, asked = 0, begin, 0.0, 0.0, False
        while worker.poll() is None:
            time.sleep(0.5)
            now, grown = time.time(), desk.log(step).stat().st_size
            if grown != size:
                longest, size, spoke = max(longest, now - spoke) if size else 0.0, grown, now
            elif asks and not asked and now - spoke > max(SILENT, 5 * longest):
                asked = True
                worker.send_signal(signal.SIGUSR1)
                desk.note(step, asked=now)
                print(f"{clock(now)} {step}: no word for {now - spoke:.0f} s. Where it stands is now in {desk.log(step)}", flush=True)
            if now - beat > BEAT:
                beat = now
                os.utime(desk.file(step))
    finally:
        if worker.poll() is None:
            worker.kill()
        code = worker.wait()
    return code


def carry_out(step: Step, place: Place, desk: Desk) -> int:
    """Runs the step's program. If its quants lie elsewhere they come to this machine's own disk first: read layer by layer over a network they would be slow."""
    words, copies = step.words(place), []
    with desk.log(step.name).open("w") as log:
        if place.copy and step.kind == "judge":
            place.copy.mkdir(parents=True, exist_ok=True)
            for i in range(words.index("--quant") + 1, len(words)) if "--quant" in words else ():
                copies.append(place.copy / Path(words[i]).name)
                shutil.rmtree(copies[-1], ignore_errors=True)
                if code := lasts(["cp", "-RL", words[i], str(copies[-1])], step.name, desk, log):
                    return code
                words[i] = str(copies[-1])
        print("requant.py", shlex.join(words), flush=True, file=log)
        code = lasts([sys.executable, str(Path(__file__).with_name("requant.py")), *words], step.name, desk, log)
    if code == 0:
        for copy in copies:
            shutil.rmtree(copy)
    return code


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the book


def line_of(quant: Quant, plan: Plan, place: Place, desk: Desk, texts: Texts) -> tuple[str, str]:
    """One quant: its row in the table, and what is said of it below."""
    judged, folder = desk.state(f"judge {quant.name}"), place.work / "judged" / place.test.stem
    if not isinstance(judged, Ended):
        making = Waits("a finished quant") if isinstance(quant.source, Path) else desk.state(f"make {quant.name}")
        now = judged if not isinstance(judged, Waits) else making
        word = {Ended: "made, to be judged", Waits: "waits"}.get(type(now), now.text)
        return f"| {quant.name} | {word} | | | | | |", ""
    told = json.loads((folder / f"{quant.name}.json").read_text())
    row = told["by_kind"]["all"]
    low, high = row["ci95"]["kl"] if row["ci95"] else (float("nan"),) * 2
    kl = f"{row['kl']:.4f} ({low:.4f} to {high:.4f})"
    change = beside = ""
    held = (desk.held(f"judge {quant.name}") or {}).get("expect")
    if quant.name != quant.against and (folder / f"{quant.against}.npz").exists():
        ours, theirs = got_of(folder, quant.name), got_of(folder, quant.against)
        share, least, most = (100 * x for x in between(theirs, ours, texts, "all"))
        word = verdict(least, most)
        change = f"{share:+.1f} % ({least:+.1f} to {most:+.1f}), " + (f"no difference seen from {quant.against}" if word == "INCONCLUSIVE" else f"{word} than {quant.against}")
        tells = f" These {len(texts.kinds)} texts would show a difference from {enough(least, most, len(texts.kinds))[0]:.1f} % up." if word == "INCONCLUSIVE" else ""
        single, halves = parts(texts)
        kinds = ", ".join([f"{kind} {100 * between(theirs, ours, texts, kind)[0]:+.1f} %" for kind in single] +
                          ["{} {:+.1f} % ({:+.1f} to {:+.1f})".format(kind, *(100 * x for x in between(theirs, ours, texts, kind))) for kind in halves])
        if held:
            word = "as expected" if held["low"] <= share <= held["high"] else "CLOSER than expected" if share < held["low"] else "FARTHER than expected"
            beside = f"- **{quant.name}**, expected before the run: {held['low']:+g} to {held['high']:+g} %{' for ' + held['why'] if held['why'] else ''}. Came out {share:+.1f} %: {word}. By kind: {kinds}.{tells}"
        else:
            beside = f"- **{quant.name}**: nobody wrote down what to expect. By kind: {kinds}.{tells}"
    learnt = f"{told['learnt']['kl']:.4f}" if "learnt" in told else ""
    if learnt and isinstance(quant.source, str) and quant.name != "plain" and (folder / "plain.json").exists():
        plain = json.loads((folder / "plain.json").read_text())
        known = by_heart((plain["by_kind"]["all"]["kl"], plain["learnt"]["kl"]), (row["kl"], told["learnt"]["kl"]))
        learnt += f", by heart {known:.1f}"
        beside += f" **It knows its texts by heart, {known:.1f}:** trust them less, then take more of them, before a cleverer rule." if beside and known >= HEART else ""
    made = place.work / "quants" / quant.name / "made.json"
    size = f"{json.loads(made.read_text())['bytes'] / 1e9:.3f}" if made.exists() else ""
    how = "finished: " + quant.source.name if isinstance(quant.source, Path) else ("gauged: " if quant.gauged else "") + shlex.join(quant.words(place)) + (f", squares by {quant.prices}" if quant.prices else "")
    return f"| {quant.name} | {how} | {size} | {kl} | {learnt} | {100 * row['agreement']:.2f} %, {row['loss']:.4f} | {change} |", beside


def book(plan: Plan, place: Place) -> str:
    desk = Desk(place.work)
    texts = Texts(place.test)
    trial = desk.state("trial")
    seen = trial.said if isinstance(trial, (Ended, Failed)) else f"The judge has not been tried yet: {trial.text}"
    if isinstance(gauge := desk.state("gauge"), Ended):
        seen += f". The gauge: {gauge.said}"
    out = [f"# {plan.path.stem}", "", f"{place.model.name}, judged on {len(texts.kinds)} texts, {int(texts.counted.sum())} places. {seen}", "",
           "| Quant | Made with | GB | KL, 95 % | On texts learnt from | Same first word, loss | Against |", "|---|---|---|---|---|---|---|"]
    rows = [line_of(one, plan, place, desk, texts) for one in plan.quants if one.name != "spoiled"]
    out += [row for row, _ in rows] + [""] + [word for _, word in rows if word]
    bad = [(step.name, state) for step in steps_of(plan) if isinstance(state := desk.state(step.name), (Failed, Dead))]
    out += ["", *(f"- `{name}` {state.text}. Its log: {desk.log(name)}" for name, state in bad)] if bad else []
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------- working


def do(step: Step, place: Place, desk: Desk) -> bool:
    """A step that was taken, from its first line to its last. True if it ended well."""
    print(f"{clock(time.time())} {step.name} begins", flush=True)
    code = carry_out(step, place, desk)
    if step.name == "trial" and code == 3:
        code = 0  # it ran, and found that this judge does not see: the book says so above every figure
    desk.note(step.name, ended=time.time(), code=code, said=desk.result(step))
    state = desk.state(step.name)
    print(f"{clock(time.time())} {step.name} {state.text}" + (f". {state.said}" if isinstance(state, Ended) else f". Its log: {desk.log(step.name)}"), flush=True)
    return isinstance(state, Ended)


def work(plan: Plan, place: Place) -> bool:
    """Everything open that this place does, in the plan's order; waits where another place has to come first. True if nothing failed."""
    apart(place.fit, place.test, *filter(None, [place.aside]))
    desk, steps = Desk(place.work), steps_of(plan)
    for step in steps:  # what failed or died before is open again, once
        if step.kind in place.does and isinstance(desk.state(step.name), (Failed, Dead)):
            desk.drop(step.name)
        if step.kind != "prices" or "prices" not in place.does or not isinstance(desk.state(step.name), Waits):
            continue
        words = step.words(place)
        squares = Path(words[words.index("--out") + 1])
        if squares.exists():
            if (squares / "prices.json").exists():
                desk.take(step, place)
                desk.note(step.name, ended=time.time(), code=0, said=f"found made in {squares}")
            else:
                shutil.rmtree(squares)  # broken off: half of the squares is of no use
    told, well = "", True
    while True:
        states = {step.name: desk.state(step.name) for step in steps}
        shut: set[str] = set()
        for step in steps:
            if isinstance(states[step.name], (Failed, Dead)) or any(need in shut for need in step.needs):
                shut.add(step.name)
        mine = [step for step in steps if step.kind in place.does and isinstance(states[step.name], Waits) and step.name not in shut]
        if not mine:
            break
        ready = next((step for step in mine if all(isinstance(states[need], Ended) for need in step.needs)), None)
        if ready is None:
            need = next(need for step in mine for need in step.needs if not isinstance(states[need], Ended))
            if told != need:
                told = need
                print(f"{clock(time.time())} {place.name} waits for {need}: {states[need].text}", flush=True)
            time.sleep(2)
            continue
        if desk.take(ready, place):
            well &= do(ready, place, desk)
    (place.work / "BOOK.md").write_text(book(plan, place))
    return well


def place_of(plan: Plan, name: str | None) -> Place:
    if name is None and len(plan.places) > 1:
        raise ValueError(f"{plan.path} has several places: say with --at which one this is, of {', '.join(one.name for one in plan.places)}")
    for one in plan.places:
        if name in (None, one.name):
            return one
    raise ValueError(f"no place {name} in {plan.path}, only {', '.join(one.name for one in plan.places)}")


def run(o: argparse.Namespace) -> None:
    plan = Plan.read(o.plan)
    place = place_of(plan, o.at or (plan.places[0].name if o.show else None))
    if o.show:
        desk = Desk(place.work)
        for step in steps_of(plan):
            print(f"{step.name:24} {desk.state(step.name).text}")
        print("\n" + book(plan, place))
        return
    well = work(plan, place)
    print("\n" + book(plan, place) + f"\nThe same in {place.work / 'BOOK.md'}")
    raise SystemExit(0 if well else 1)


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("trials", help="a list of quants made, judged and compared", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path)
    p.add_argument("--at", help="which of the plan's places this is")
    p.add_argument("--show", action="store_true", help="only say how it stands")
    p.set_defaults(run=run)
