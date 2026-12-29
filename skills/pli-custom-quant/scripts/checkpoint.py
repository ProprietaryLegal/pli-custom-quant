# SPDX-License-Identifier: Apache-2.0
"""The original with its rounded matrices exchanged, as one model that others can load: the published form of NVIDIA's Model Optimizer.

NVFP4 is written as `X.weight` (two codes a byte), `X.weight_scale` (E4M3, one for sixteen) and `X.weight_scale_2` (FP32, one a matrix); FP8 as `X.weight` in E4M3 and
`X.weight_scale`. config.json and hf_quant_config.json say which matrix has which form and that activations stay in full (W4A16_NVFP4, W8A16_FP8). All else is the original's,
byte by byte. The new files are read again and every matrix is held against what `make` wrote. With --like a published quant of the same model is the measure of names, types
and shapes.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from walk import BESIDE, Checkpoint

ALGO: dict[str, dict[str, Any]] = {"nvfp4": {"quant_algo": "W4A16_NVFP4", "group_size": 16}, "fp8": {"quant_algo": "W8A16_FP8"}}
WIDTH = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F16": 2, "BF16": 2, "I32": 4, "F32": 4, "I64": 8, "F64": 8}
LEFT = re.compile(r"(\.safetensors|\.bin|\.pt|\.pth|\.gguf|\.index\.json|^README\.md|^config\.json|^hf_quant_config\.json|^\..*)$", re.I)
OF_ACTIVATIONS = re.compile(r"\.(input|output|k|v|q)_scale$")


def declaration(forms: dict[str, str], matrices: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """What config.json and hf_quant_config.json say. `matrices`: every weight a reader might take for a rounded one."""
    layers = {name.removesuffix(".weight"): ALGO[form] for name, form in forms.items()}
    kept = sorted(name.removesuffix(".weight") for name in matrices if name not in forms)
    if len(set(forms.values())) == 1:
        how = next(iter(layers.values()))
        inner: dict[str, Any] = {**how, "kv_cache_quant_algo": None, "exclude_modules": kept}
    else:
        inner = {"quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None, "exclude_modules": kept, "quantized_layers": layers}
    outer = {"quant_method": "modelopt", **{key: value for key, value in inner.items() if key != "exclude_modules"}, "ignore": kept}
    return outer, {"producer": {"name": "pli-custom-quant", "version": "1"}, "quantization": inner}


def differences(made: Checkpoint, like: Checkpoint) -> list[str]:
    """Where our files are not what the published quant's are. One number may be written with one place or with none; scales of activations are theirs alone."""
    wrong = []
    form = lambda at, name: (lambda kind, shape: (kind, [] if shape == [1] else shape))(*at.form(name))
    ours, theirs = ({name for name in at.places if not OF_ACTIVATIONS.search(name)} for at in (made, like))
    for name in sorted(ours ^ theirs):
        wrong.append(f"{name} is only in {'ours' if name in ours else 'theirs'}")
    for name in sorted(ours & theirs):
        if form(made, name) != form(like, name):
            wrong.append(f"{name} is {form(made, name)}, theirs is {form(like, name)}")
    return wrong


def tied_heads(original: Checkpoint, config: dict[str, Any]) -> set[str]:
    """Heads that config.json ties to the table of words and that are its very copy: published quants leave them out."""
    if not (config.get("tie_word_embeddings") or (config.get("text_config") or {}).get("tie_word_embeddings")):
        return set()
    tables = [name for name in original.names if name.endswith("embed_tokens.weight")]
    heads = [name for name in original.names if name.endswith("lm_head.weight")]
    return {head for head in heads if any(original.form(head) == original.form(table) and torch.equal(original.raw(head), original.raw(table)) for table in tables)}


def run(o: argparse.Namespace) -> None:
    original, made = Checkpoint(o.model), Checkpoint(o.made)
    told = json.loads((o.made / "made.json").read_text())
    forms = {name: one["form"] for name, one in told["matrices"].items()}
    if not forms or not set(forms.values()) <= set(ALGO):
        raise ValueError(f"no published declaration is known here for {sorted(set(forms.values())) or 'a quant without rounded matrices'}")
    if told["options"]["rule"] == "spoiled":
        raise ValueError("this quant was spoiled on purpose")
    config = json.loads((o.model / "config.json").read_text())
    left_out = tied_heads(original, config) - set(forms)
    names = [name for name in original.names if name not in left_out]
    o.out.mkdir(parents=True, exist_ok=False)
    order: list[tuple[Checkpoint, str]] = []
    for name in (name for name in original.places if name not in left_out):
        stem = name.removesuffix(".weight")
        order += [(made, key) for key in made.places if key == name or key.startswith(stem + ".") and BESIDE.search(key)] if name in forms else [(original, name)]
    size = lambda at, name: WIDTH[at.form(name)[0]] * torch.Size(at.form(name)[1]).numel()
    files: list[list[tuple[Checkpoint, str]]] = [[]]
    room = o.file * 1e9
    for at, name in order:
        if files[-1] and size(at, name) > room:
            files.append([])
            room = o.file * 1e9
        files[-1].append((at, name))
        room -= size(at, name)
    places: dict[str, str] = {}
    for i, some in enumerate(files, 1):
        file = "model.safetensors" if len(files) == 1 else f"model-{i:05}-of-{len(files):05}.safetensors"
        save_file({name: at.raw(name).contiguous() for at, name in some}, o.out / file, metadata={"format": "pt"})
        places |= {name: file for _, name in some}
    total = sum(size(at, name) for at, name in order)
    if len(files) > 1:
        (o.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(places.items()))}, indent=2) + "\n")
    matrices = [name for name in original.names if len(original.form(name)[1]) == 2 and name.endswith(".weight") and not re.search(r"embed|wte", name)]
    outer, inner = declaration(forms, matrices)
    (o.out / "config.json").write_text(json.dumps(config | {"quantization_config": outer}, indent=2) + "\n")
    (o.out / "hf_quant_config.json").write_text(json.dumps(inner, indent=2) + "\n")
    copied = [p.name for p in o.model.iterdir() if p.is_file() and not LEFT.search(p.name)]
    for name in copied:
        shutil.copyfile(o.model / name, o.out / name)

    again = Checkpoint(o.out)
    if sorted(again.names) != sorted(names):
        raise ArithmeticError("the new files do not hold the original's weights, each once")
    for name in names:
        right = torch.equal(again.tensor(name), made.tensor(name)) if name in forms else torch.equal(again.raw(name), original.raw(name))
        if not right:
            raise ArithmeticError(f"{name} does not come back as it was written")
    print(f"{total / 1e9:.3f} GB in {len(files)} files; {len(forms)} matrices rounded, {len(names) - len(forms)} weights the original's; all read back. Copied: {', '.join(sorted(copied))}")
    if left_out:
        print(f"Left out, for config.json ties it to the table of words and it is the same byte by byte: {', '.join(sorted(left_out))}")
    if not any(name.upper().startswith("LICEN") for name in copied):
        print("No licence file came with the original: add it, and say what was changed, before this goes to anyone.")
    if o.like:
        wrong = differences(again, Checkpoint(o.like))
        print("\n".join([f"{len(wrong)} differences from the names, types and shapes of {o.like}", *wrong[:20]]))
        raise SystemExit(1 if wrong else 0)


def add(sub: Any, common: Callable[[argparse.ArgumentParser], None]) -> None:
    p = sub.add_parser("checkpoint", help="one model that others can load", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="the original")
    p.add_argument("--made", type=Path, required=True, help="the folder that make wrote")
    p.add_argument("--out", type=Path, required=True, help="a new folder")
    p.add_argument("--like", type=Path, help="a published quant of the same model")
    p.add_argument("--file", type=float, default=4.5, help="GB in a file")
    p.set_defaults(run=run)
