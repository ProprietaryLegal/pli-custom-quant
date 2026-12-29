# SPDX-License-Identifier: Apache-2.0
"""The original with its rounded matrices exchanged, as one model that others can load.

--as modelopt, the form of NVIDIA's Model Optimizer: NVFP4 is `X.weight` (two codes a byte), `X.weight_scale` (E4M3, one for sixteen) and `X.weight_scale_2` (FP32, one a
matrix); FP8 is `X.weight` in E4M3 and `X.weight_scale`. config.json and hf_quant_config.json say which matrix has which form and that activations stay in full (W4A16_NVFP4,
W8A16_FP8).
--as compressed-tensors, the form of llm-compressor: NVFP4 is `X.weight_packed`, `X.weight_scale` and `X.weight_global_scale`, which divides; INT8 is `X.weight_packed` with
one scale a row. vLLM reads it on cards that have no FP8 of their own, such as an RTX 3090, NVFP4 beside INT8 and a rounded head included.

All else is the original's, byte by byte. The new files are read again and every matrix is held against what `make` wrote. With --like a published quant of the same model is
the measure of names, types and shapes.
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
from torch import Tensor

from fourbit import Blocks, Int8
from walk import BESIDE, Checkpoint

ALGO: dict[str, dict[str, Any]] = {"nvfp4": {"quant_algo": "W4A16_NVFP4", "group_size": 16}, "fp8": {"quant_algo": "W8A16_FP8"}}
PACKED: dict[str, tuple[str, dict[str, Any]]] = {"nvfp4": ("nvfp4-pack-quantized", {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16}),
                                                 "int8": ("pack-quantized", {"num_bits": 8, "type": "int", "strategy": "channel", "group_size": None})}
WIDTH = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F16": 2, "BF16": 2, "I32": 4, "F32": 4, "I64": 8, "F64": 8}
LEFT = re.compile(r"(\.safetensors|\.bin|\.pt|\.pth|\.gguf|\.index\.json|^README\.md|^config\.json|^hf_quant_config\.json|^\..*)$", re.I)
OF_ACTIVATIONS = re.compile(r"\.(input|output|k|v|q)_scale$")
HEAD = "lm_head.weight"

Declared = dict[str, dict[str, Any]]  # what config.json calls quantization_config, and further files by name


def by_modelopt(forms: dict[str, str], matrices: list[str]) -> Declared:
    """`matrices`: every weight a reader might take for a rounded one."""
    layers = {name.removesuffix(".weight"): ALGO[form] for name, form in forms.items()}
    kept = sorted(name.removesuffix(".weight") for name in matrices if name not in forms)
    if len(set(forms.values())) == 1:
        how = next(iter(layers.values()))
        inner: dict[str, Any] = {**how, "kv_cache_quant_algo": None, "exclude_modules": kept}
    else:
        inner = {"quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None, "exclude_modules": kept, "quantized_layers": layers}
    outer = {"quant_method": "modelopt", **{key: value for key, value in inner.items() if key != "exclude_modules"}, "ignore": kept}
    return {"config.json": outer, "hf_quant_config.json": {"producer": {"name": "pli-custom-quant", "version": "1"}, "quantization": inner}}


def by_compressed_tensors(forms: dict[str, str], matrices: list[str]) -> Declared:
    """A group for each form. Layers are named one by one unless all of them have one form and the head is not among them: then "Linear" and what is left out, as published quants say it."""
    alike = len(set(forms.values())) == 1 and not any(name.endswith(HEAD) for name in forms)
    groups = {}
    for i, form in enumerate(sorted(set(forms.values()), reverse=True)):
        packing, weights = PACKED[form][0], dict(PACKED[form][1])
        targets = ["Linear"] if alike else sorted(name.removesuffix(".weight") for name, other in forms.items() if other == form)
        weights |= {"symmetric": True, "dynamic": False, "actorder": None, "block_structure": None, "observer": "minmax", "observer_kwargs": {}}
        groups[f"group_{i}"] = {"format": packing, "targets": targets, "weights": weights, "input_activations": None, "output_activations": None}
    return {"config.json": {"quant_method": "compressed-tensors", "format": groups["group_0"]["format"] if len(groups) == 1 else "mixed-precision", "quantization_status": "compressed",
                            "global_compression_ratio": None, "kv_cache_scheme": None, "ignore": sorted(name.removesuffix(".weight") for name in matrices if name not in forms),
                            "config_groups": groups}}


def as_modelopt(name: str, made: Checkpoint) -> dict[str, Tensor]:
    """As `make` wrote it."""
    return {key: made.raw(key) for key in (name, *(f"{name}{end}" for end in ("_scale", "_scale_2"))) if key in made.places}


def as_compressed_tensors(name: str, made: Checkpoint) -> dict[str, Tensor]:
    held = made.rounded(name)
    if isinstance(held, Blocks):
        return {f"{name}_packed": held.codes[:, 0::2] | held.codes[:, 1::2] << 4, f"{name}_scale": held.scales.view(torch.float8_e4m3fn), f"{name}_global_scale": torch.tensor([1 / held.matrix_scale])}
    if not isinstance(held, Int8) or held.values.shape[1] % 4:
        raise ValueError(f"{name} has no such form here: {type(held).__name__}")
    whole = held.values.contiguous().view(torch.uint8) ^ 128
    return {f"{name}_packed": whole.view(torch.int32), f"{name}_scale": held.scales, f"{name}_shape": torch.tensor(held.values.shape)}


KINDS: dict[str, tuple[set[str], Callable[[dict[str, str], list[str]], Declared], Callable[[str, Checkpoint], dict[str, Tensor]]]] = {
    "modelopt": (set(ALGO), by_modelopt, as_modelopt), "compressed-tensors": (set(PACKED), by_compressed_tensors, as_compressed_tensors)}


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


def is_tied(config: dict[str, Any]) -> bool:
    return bool(config.get("tie_word_embeddings") or (config.get("text_config") or {}).get("tie_word_embeddings"))


def tied_heads(original: Checkpoint, config: dict[str, Any]) -> set[str]:
    """Heads that config.json ties to the table of words and that are its very copy: published quants leave them out."""
    if not is_tied(config):
        return set()
    tables = [name for name in original.names if name.endswith("embed_tokens.weight")]
    heads = [name for name in original.names if name.endswith(HEAD)]
    return {head for head in heads if any(original.form(head) == original.form(table) and torch.equal(original.raw(head), original.raw(table)) for table in tables)}


def untie(o: argparse.Namespace) -> None:
    """Links to the original's files, one new file with the head, and a config.json that no longer ties it."""
    original, config = Checkpoint(o.model), json.loads((o.model / "config.json").read_text())
    if not is_tied(config):
        raise ValueError("this model's head is its own already")
    (table,) = [name for name in original.names if name.endswith("embed_tokens.weight")]
    o.out.mkdir(parents=True, exist_ok=False)
    for path in o.model.iterdir():
        if path.is_file() and path.name not in ("config.json", "model.safetensors.index.json"):
            (o.out / path.name).symlink_to(path.resolve())
    save_file({HEAD: original.raw(table).contiguous()}, o.out / "head.safetensors", metadata={"format": "pt"})
    (o.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": original.places | {HEAD: "head.safetensors"}}, indent=0))
    for part in (config, config.get("text_config") or {}):
        part.update({"tie_word_embeddings": False} if "tie_word_embeddings" in part or part is config else {})
    (o.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{o.out}: the same model with a head of its own, a copy of {table}. Take it as the original in every further step")


def run(o: argparse.Namespace) -> None:
    original, made = Checkpoint(o.model), Checkpoint(o.made)
    told = json.loads((o.made / "made.json").read_text())
    forms = {name: one["form"] for name, one in told["matrices"].items()}
    known, declare, tensors_of = KINDS[o.kind]
    if not forms or not set(forms.values()) <= known:
        raise ValueError(f"no declaration in the form of {o.kind} is known here for {sorted(set(forms.values())) or 'a quant without rounded matrices'}, only for {sorted(known)}")
    if told["options"]["rule"] == "spoiled":
        raise ValueError("this quant was spoiled on purpose")
    config = json.loads((o.model / "config.json").read_text())
    left_out = tied_heads(original, config) - set(forms)
    names = [name for name in original.places if name not in left_out]
    o.out.mkdir(parents=True, exist_ok=False)
    bytes_of = lambda at, name: WIDTH[at.form(name)[0]] * torch.Size(at.form(name)[1]).numel()
    files: list[list[str]] = [[]]
    room = o.file * 1e9
    for name in names:
        size = sum(bytes_of(made, key) for key in as_modelopt(name, made)) if name in forms else bytes_of(original, name)
        if files[-1] and size > room:
            files.append([])
            room = o.file * 1e9
        files[-1].append(name)
        room -= size
    places: dict[str, str] = {}
    total = 0
    for i, some in enumerate(files, 1):
        file = "model.safetensors" if len(files) == 1 else f"model-{i:05}-of-{len(files):05}.safetensors"
        tensors = {key: tensor.contiguous() for name in some for key, tensor in (tensors_of(name, made) if name in forms else {name: original.raw(name)}).items()}
        save_file(tensors, o.out / file, metadata={"format": "pt"})
        places |= dict.fromkeys(tensors, file)
        total += sum(tensor.nbytes for tensor in tensors.values())
    if len(files) > 1:
        (o.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(places.items()))}, indent=2) + "\n")
    matrices = [name for name in original.names if len(original.form(name)[1]) == 2 and name.endswith(".weight") and not re.search(r"embed|wte", name)]
    declared = declare(forms, matrices)
    (o.out / "config.json").write_text(json.dumps(config | {"quantization_config": declared.pop("config.json")}, indent=2) + "\n")
    for name, words in declared.items():
        (o.out / name).write_text(json.dumps(words, indent=2) + "\n")
    copied = [p.name for p in o.model.iterdir() if p.is_file() and not LEFT.search(p.name)]
    for name in copied:
        shutil.copyfile(o.model / name, o.out / name)

    again = Checkpoint(o.out)
    if sorted(again.names) != sorted(name for name in names if not BESIDE.search(name)):
        raise ArithmeticError("the new files do not hold the original's weights, each once")
    near = 0.0 if o.kind == "modelopt" else 1e-6  # one over one over the matrix's scale
    for name in names:
        right = torch.allclose(again.tensor(name), made.tensor(name), rtol=near, atol=0) if name in forms else torch.equal(again.raw(name), original.raw(name))
        if not right:
            raise ArithmeticError(f"{name} does not come back as it was written")
    print(f"{total / 1e9:.3f} GB in {len(files)} files, as {o.kind}; {len(forms)} matrices rounded, {len(names) - len(forms)} weights the original's; all read back. Copied: {', '.join(sorted(copied))}")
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
    p.add_argument("--made", type=Path, required=True, help="the folder that make wrote")
    p.add_argument("--as", dest="kind", choices=tuple(KINDS), default="modelopt", help="whose form")
    p.add_argument("--like", type=Path, help="a published quant of the same model")
    p.add_argument("--file", type=float, default=4.5, help="GB in a file")
    p.set_defaults(run=run)
    q = sub.add_parser("untie", help="a copy of a model whose head is its table of words, with a head of its own", description=untie.__doc__)
    q.set_defaults(run=untie)
    for one in (p, q):
        one.add_argument("--model", type=Path, required=True, help="the original")
        one.add_argument("--out", type=Path, required=True, help="a new folder")
