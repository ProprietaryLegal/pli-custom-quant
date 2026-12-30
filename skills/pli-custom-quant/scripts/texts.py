# SPDX-License-Identifier: Apache-2.0
"""Sets of texts in words of a model.

    texts fetch    --out documents.jsonl                                   public texts and prompts from the collections of templates/collections.json
    texts answers  --model M --documents documents.jsonl --split S --out answers.jsonl      the model's own answers to the prompts of a split, in its chat form.
                   A model too large for one card answers from the server that runs it: --server http://localhost:8000 (vLLM, SGLang, llama.cpp), --rows questions at once
    texts rows     --model M --documents documents.jsonl --split S --out S.safetensors [--answers answers.jsonl]

`fit` is what a quant is calibrated on, `test` what it is judged on, `aside` a few texts by which `gauge` finds how far `fit` may be trusted: each from collections of its own,
always, for the manner of a collection is learnt with its texts. A set names its collections, and wherever two sets meet, `trials`, `gauge` and the judge stop if they share one,
whoever made them. For your own work write documents.jsonl yourself: a line a text,
{"split", "kind", "source", "text"}, and "prompt": true where the text is a question to the model. It stays on your machine; only `fetch` uses the network.

A row is the beginning of one text; texts that are too short are left out, and a kind without a single row is an error. Answers of a kind fill rows one after another. The
file holds `tokens` [rows, length] and `counted`: 1 at the places whose next word is judged or learnt from. In a text that is every place, in a conversation only where
the model speaks.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from engine import ask

HERE = Path(__file__).resolve().parents[1] / "templates" / "collections.json"


def lines(urls: list[str], most: int) -> Iterator[dict[str, Any]]:
    """The first `most` records of every file of JSON lines, packed or not; the rest is not fetched."""
    for url in urls:
        yield from records(url, most)


def records(url: str, most: int) -> Iterator[dict[str, Any]]:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "requant"}), timeout=60) as answer:
        opened: Any = gzip.open(answer) if ".gz" in url else answer
        for _, line in zip(range(most), opened):
            yield json.loads(line)


def fetch(o: argparse.Namespace) -> None:
    out, places = [], json.loads(o.collections.read_text())
    every, before = Counter((place["split"], place["kind"]) for place in places), Counter[tuple[str, str]]()
    for place in places:
        prompt, home, each = bool(place.get("prompt")), (place["split"], place["kind"]), place.get("each", o.each)  # "each": a number of its own, whatever --each says
        most = place.get("most", o.most) * max(32, each) // 32
        share = lambda first: each * place.get("times", 1) * first // every[home]  # so many of a kind's texts come from its first collections
        wanted = share(before[home] + 1) - share(before[home])
        before[home] += 1
        fits = lambda text: 20 < len(text) < 4000 if prompt else len(text) >= o.characters
        pool = [(i, one[place["field"]]) for i, one in enumerate(lines(place["url"] if isinstance(place["url"], list) else [place["url"]], most))
                if all(one[key] == value for key, value in place.get("where", {}).items()) and fits(one[place["field"]])]
        random.Random(o.seed).shuffle(pool)
        if len(pool) < wanted:
            raise ValueError(f"{place['source']}: {len(pool)} texts that fit among the first {most}, {wanted} are wanted")
        out += [{"split": place["split"], "kind": place["kind"], "source": f"{place['source']}#{i}", "text": text, "prompt": prompt} for i, text in pool[:wanted]]
        print(f"{place['split']:5} {place['kind']:8} {wanted} of {len(pool)} from {place['source']} ({place['licence']})")
    o.out.write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for one in out), encoding="utf-8")


def home(one: dict[str, Any]) -> str:
    return str(one["source"]).partition("#")[0]


def collections(path: Path) -> set[str]:
    """Where the texts of a set were taken from, or those of a folder of squares."""
    note = path / "prices.json" if path.is_dir() else path.with_suffix(".json")
    told: dict[str, Any] = json.loads(note.read_text())
    if "collections" not in told:
        raise ValueError(f'{note} does not say from which collections its texts are, as older ones did not. Write them in: "collections": ["one", "another"]')
    return set(told["collections"])


def apart(*sets: Path) -> None:
    """Two sets made hours apart, each rightly, may still share a collection, and then the judge flatters what was learnt from it (T54)."""
    for one, other in combinations(sets, 2):
        if both := collections(one) & collections(other):
            raise ValueError(f"{one} and {other} both have texts from {', '.join(sorted(both))}: neither the judge nor the gauge may know what was learnt from")


def documents(path: Path, split: str, prompt: bool) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    every = json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(line) for line in raw.split("\n") if line]  # splitlines would also part a text at U+2028
    homes: dict[str, str] = {}
    for one in every:
        if homes.setdefault(home(one), one["split"]) != one["split"]:
            raise ValueError(f"{home(one)} is in the splits {homes[home(one)]} and {one['split']}: neither the judge nor the gauge may know what was learnt from")
    return [one for one in every if one["split"] == split and bool(one.get("prompt")) == prompt]


def tokenizer_of(folder: Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def in_chat(tokenizer: Any, text: str) -> list[int]:
    words: list[int] = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, return_dict=False)
    return words


def served(o: argparse.Namespace, asked: list[dict[str, Any]]) -> None:
    """By OpenAI's /v1/completions, the prompt in words of the model. The words of the answer are the server's own where it tells them, else its text taken apart again."""
    tokenizer, settings = tokenizer_of(o.model), o.model / "generation_config.json"
    drawn = {key: value for key, value in (json.loads(settings.read_text()) if settings.exists() else {}).items() if key in ("temperature", "top_p", "top_k")}
    name = ask(o.server, "/v1/models")["data"][0]["id"]

    def answer(one: dict[str, Any]) -> dict[str, Any]:
        given = in_chat(tokenizer, one["text"])
        said = ask(o.server, "/v1/completions", {"model": name, "prompt": given, "max_tokens": o.length, "seed": o.seed, "return_token_ids": True, "skip_special_tokens": False, **drawn})["choices"][0]
        return {"kind": one["kind"], "source": one["source"], "given": len(given), "words": given + (said.get("token_ids") or tokenizer(said["text"], add_special_tokens=False).input_ids)}

    count = 0
    with ThreadPoolExecutor(o.rows) as pool, o.out.open("w") as file:
        for i, line in enumerate(pool.map(answer, asked), 1):
            file.write(json.dumps(line) + "\n")
            count += len(line["words"]) - line["given"]
            print(f"{i} of {len(asked)} prompts, {count} words said", flush=True)


@torch.inference_mode()
def answers(o: argparse.Namespace) -> None:
    """Drawn with the maker's own settings. Without a server the model must fit the device whole."""
    from transformers import AutoModelForCausalLM

    asked = documents(o.documents, o.split, True)
    if not asked:
        raise ValueError(f"no prompts in the split {o.split}")
    if o.server:
        return served(o, asked)
    tokenizer = tokenizer_of(o.model)
    model = AutoModelForCausalLM.from_pretrained(o.model, dtype=torch.float16 if o.fast else torch.float32, local_files_only=True, trust_remote_code=False).to(o.device).eval()
    torch.manual_seed(o.seed)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ends = model.generation_config.eos_token_id
    ends = set(ends if isinstance(ends, list) else [ends])
    count = 0
    with o.out.open("w") as file:
        for start in range(0, len(asked), o.rows):
            some = asked[start : start + o.rows]
            words = [in_chat(tokenizer, one["text"]) for one in some]
            wide = max(map(len, words))
            given = torch.tensor([[pad] * (wide - len(w)) + w for w in words], device=o.device)
            seen = torch.tensor([[0] * (wide - len(w)) + [1] * len(w) for w in words], device=o.device)
            said = model.generate(given, attention_mask=seen, max_new_tokens=o.length, pad_token_id=pad)[:, wide:].tolist()
            for one, w, new in zip(some, words, said):
                stop = next((i + 1 for i, word in enumerate(new) if word in ends), len(new))
                file.write(json.dumps({"kind": one["kind"], "source": one["source"], "given": len(w), "words": w + new[:stop]}) + "\n")
                count += stop
            print(f"{start + len(some)} of {len(asked)} prompts, {count} words said", flush=True)


Row = tuple[str, list[int], list[int], str]


def packed(path: Path, length: int) -> Iterator[Row]:
    said = [json.loads(line) for line in path.read_text().splitlines()]
    for kind in dict.fromkeys(one["kind"] for one in said):
        words: list[int] = []
        counted: list[int] = []
        first = 0
        for i, one in enumerate(said):
            if one["kind"] != kind:
                continue
            words += one["words"]
            counted += [int(at + 1 >= one["given"]) for at in range(len(one["words"]) - 1)] + [0]
            while len(words) >= length:
                yield kind, words[:length], counted[:length], f"{path.name}#{first}-{i}"
                words, counted, first = words[length:], counted[length:], i


def in_turn(kinds: list[str], count: int) -> list[int]:
    """The places of `count` texts, every kind in turn."""
    return sorted(range(len(kinds)), key=lambda i: (kinds[:i].count(kinds[i]), i))[:count]


def written(got: list[Row], own: set[str], homes: set[str], split: str, out: Path) -> None:
    counted = torch.tensor([places for _, _, places, _ in got], dtype=torch.uint8)
    save_file({"tokens": torch.tensor([words for _, words, _, _ in got], dtype=torch.int32), "counted": counted}, out)
    out.with_suffix(".json").write_text(json.dumps({"split": split, "own": sorted(own), "collections": sorted(homes), "kinds": [kind for kind, *_ in got], "from": [where for *_, where in got]}, indent=0))
    print(f"{out}: {dict(Counter(kind for kind, *_ in got))} rows of {len(got[0][1])} words, {int(counted.sum())} places that count, from {len(homes)} collections")


def rows(o: argparse.Namespace) -> None:
    tokenizer = tokenizer_of(o.model)
    got: list[Row] = []
    homes = {home(json.loads(line)) for line in o.answers.read_text().splitlines()} if o.answers else set()  # of the questions: the answers follow their manner
    wanted = documents(o.documents, o.split, False)
    for one in wanted:
        words = tokenizer(one["text"][: 20 * o.length]).input_ids[: o.length]
        if len(words) == o.length:
            got.append((one["kind"], words, [1] * o.length, one["source"]))
            homes.add(home(one))
    said = list(packed(o.answers, o.length)) if o.answers else []
    own = {kind for kind, *_ in said}
    if both := own & {kind for kind, *_ in got}:
        raise ValueError(f"{', '.join(sorted(both))}: both texts and the model's own answers; give the questions a kind of their own, for the judge tells the two apart")
    got += said
    kinds = [kind for kind, *_ in got]
    if missing := {one["kind"] for one in wanted} - set(kinds):
        raise ValueError(f"no text of {o.length} words in {', '.join(sorted(missing))}")
    if not got:
        raise ValueError(f"no texts in the split {o.split}")
    written(got, own, homes, o.split, o.out)


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("texts", help="sets of texts to calibrate and to judge on", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_subparsers(dest="what", required=True)
    f = what.add_parser("fetch", help="public texts and prompts")
    f.add_argument("--collections", type=Path, default=HERE)
    f.add_argument("--each", type=int, default=32, help="texts of every kind, shared among its collections, and three times as many questions, for the model's answers to be a quarter of all. The template holds 147")
    f.add_argument("--characters", type=int, default=8000, help="the shortest text that is taken")
    f.add_argument("--most", type=int, default=3000, help="records read of a collection that does not name its own number; with --each over 32 as many times more")
    f.set_defaults(run=fetch)
    a = what.add_parser("answers", help="the model's own answers to the prompts of a split")
    r = what.add_parser("rows", help="texts and answers as rows of one length")
    for q in (a, r):
        common(q)
        q.add_argument("--documents", type=Path, required=True)
        q.add_argument("--split", required=True)
    a.add_argument("--length", type=int, default=512, help="the longest answer in words")
    a.add_argument("--server", help="the address of a server that runs the model, for one too large for a card")
    a.set_defaults(run=answers)
    r.add_argument("--length", type=int, default=1024)
    r.add_argument("--answers", type=Path)
    r.set_defaults(run=rows)
    for q in (f, a, r):
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--seed", type=int, default=1229)
