# SPDX-License-Identifier: Apache-2.0
"""Any causal model of Transformers whose layers stand in a list, one layer in memory at a time.

The model's own code runs, so masks, positions, experts and what follows the last layer are the maker's. Weights come from safetensors files, plain or in a form the reader
below knows, through Transformers' own renaming. Every product with a matrix goes through torch's `linear`, which is watched: that is how prices.py sees what a matrix reads
and what is sent back to it, in a fused bank of experts (a parameter [experts, rows, columns]) as in a layer of its own.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import WeightConverter, WeightRenaming, convert_and_load_state_dict_in_model, rename_source_key
from transformers.modeling_utils import LoadStateDictConfig
from transformers.utils import logging

from fourbit import MXFP4, NVFP4, Blocks, Eight, Int8, codes_of

logging.disable_progress_bar()

# ---------------------------------------------------------------------------------------------------------------------------------------------------- where weights come from


class Source(Protocol):
    names: list[str]

    def tensor(self, name: str) -> Tensor: ...


BESIDE = re.compile(r"\.(weight_scale|weight_scale_2|weight_global_scale|weight_shape|scale|weight_zero_point|(input|output|k|v|q|kv_cache)_(scale|zero_point|global_scale))$")


def plain_names(places: Iterable[str]) -> list[str]:
    return [name.removesuffix("_packed") for name in places if not BESIDE.search(name)]


class Checkpoint:
    """A folder of safetensors files. `names` are those of the plain weights, whatever form they lie in; `tensor` gives them in full."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            self.places: dict[str, str] = json.loads(index.read_text())["weight_map"]
        else:
            files = sorted(self.folder.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"no safetensors files in {self.folder}")
            self.places = {}
            for path in files:
                with safe_open(path, "pt") as file:
                    self.places |= dict.fromkeys(file.keys(), path.name)
        self.files: dict[str, Any] = {}
        self.names = plain_names(self.places)

    def file(self, name: str) -> Any:
        place = self.places[name]
        if place not in self.files:
            self.files[place] = safe_open(self.folder / place, "pt")
        return self.files[place]

    def form(self, name: str) -> tuple[str, list[int]]:
        """Type and shape as the head of the file has them."""
        held = self.file(name).get_slice(name)
        return held.get_dtype(), held.get_shape()

    def raw(self, name: str) -> Tensor:
        held: Tensor = self.file(name).get_tensor(name)
        return held

    def mark(self) -> str:
        """Tells these weights from any others of the same names and shapes, such as a model trained further: a digest of every tensor's first row."""
        digest = hashlib.sha256()
        for name in sorted(self.places):
            shape = self.form(name)[1]
            row = self.file(name).get_slice(name)[:1] if shape else self.raw(name)
            digest.update(f"{name} {shape}".encode() + row.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()[:12]

    def rounded(self, name: str) -> Blocks | Eight | Int8 | None:
        """The matrix `name` (with `.weight`) as it was rounded; None if it is plain."""
        stem = name.removesuffix(".weight")
        packed = f"{name}_packed" in self.places  # by llm-compressor
        if packed and f"{stem}.weight_global_scale" in self.places:  # there the matrix's scale divides
            scales = self.raw(f"{stem}.weight_scale").view(torch.uint8)
            return Blocks(NVFP4, codes_of(self.raw(f"{name}_packed")), scales, 1 / float(self.raw(f"{stem}.weight_global_scale")))
        kind, shape = self.form(f"{name}_packed" if packed else name)
        if f"{stem}.weight_scale_2" in self.places and kind == "U8":
            return Blocks(NVFP4, codes_of(self.raw(name)), self.raw(f"{stem}.weight_scale").view(torch.uint8), float(self.raw(f"{stem}.weight_scale_2")))
        if f"{stem}.scale" in self.places and kind == "U8":
            codes, scales = codes_of(self.raw(name)), self.raw(f"{stem}.scale").view(torch.uint8)
            if codes.shape[1] == MXFP4.group * scales.shape[1]:
                return Blocks(MXFP4, codes, scales, 1.0)
        if kind == "F8_E4M3" and f"{stem}.weight_scale" in self.places and self.raw(f"{stem}.weight_scale").numel() == 1:
            return Eight(self.raw(name), float(self.raw(f"{stem}.weight_scale")))
        if kind in ("I8", "I32") and f"{stem}.weight_zero_point" not in self.places and self.raw(f"{stem}.weight_scale").numel() == shape[0]:
            scales = self.raw(f"{stem}.weight_scale").view(-1, 1)
            if not packed:
                return Int8(self.raw(name), scales)
            whole = self.raw(f"{name}_packed").view(torch.uint8)
            if whole.shape[1] == int(self.raw(f"{stem}.weight_shape")[1]):  # four numbers in 32 bits, each with 128 added
                return Int8((whole ^ 128).view(torch.int8), scales)
        if kind not in ("F64", "F32", "F16", "BF16"):
            raise ValueError(f"{name} in {self.folder} has a form this reader does not know: {kind} with {[p for p in self.places if p.startswith(stem + '.')]}")
        return None

    def tensor(self, name: str) -> Tensor:
        held = self.rounded(name) if f"{name}_packed" in self.places or self.form(name)[0] not in ("F64", "F32", "F16", "BF16") else None
        return self.raw(name).float() if held is None else held.dense()


class Mixed:
    """The first pattern found in a weight's name says which source it comes from."""

    def __init__(self, rules: list[tuple[str, Source]]):
        self.rules = [(re.compile(pattern), source) for pattern, source in rules]
        self.names = list(dict.fromkeys(name for _, source in rules for name in source.names))

    def tensor(self, name: str) -> Tensor:
        for pattern, source in self.rules:
            if pattern.search(name) and name in source.names:
                return source.tensor(name)
        raise KeyError(f"no source for {name}")


class Over:
    """`first` where it has a weight, else `second`: a folder of rounded matrices over the original."""

    def __init__(self, first: Source, second: Source):
        self.first, self.second, self.mine = first, second, set(first.names)
        self.names = second.names

    def tensor(self, name: str) -> Tensor:
        return (self.first if name in self.mine else self.second).tensor(name)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- products

FP32, FP16, COMPUTE_FP32, DEFAULT = 0, 2, 68, -1  # cudaDataType_t, cublasComputeType_t, cublasGemmAlgo_t
_library: ctypes.CDLL | None = None
_handles = threading.local()


def product(a: Tensor, b: Tensor, *, turn_a: bool = False, turn_b: bool = False, out: Tensor | None = None, factor: float = 1.0, keep: float = 0.0) -> Tensor:
    """out = factor x (a or its transpose) @ (b or its transpose) + keep x out, in FP32. Factors in FP16 go to the tensor cores of a card, the sums stay in FP32: cuBLAS has
    such a product, PyTorch has no door to it."""
    global _library
    a, b = a.contiguous(), b.contiguous()
    if a.dtype != torch.half:
        y = (a.mT if turn_a else a) @ (b.mT if turn_b else b)
        return y * factor if out is None else out.mul_(keep).add_(y, alpha=factor)
    rows, inner = (a.shape[1], a.shape[0]) if turn_a else a.shape
    inner_b, columns = (b.shape[1], b.shape[0]) if turn_b else b.shape
    if inner != inner_b or b.dtype != torch.half or a.device != b.device or a.device.type != "cuda":
        raise ValueError(f"no such product: {a.dtype} {list(a.shape)} on {a.device} with {b.dtype} {list(b.shape)} on {b.device}")
    out = torch.zeros(rows, columns, device=a.device) if out is None else out
    if _library is None:
        torch.cuda.init()
        _library = ctypes.CDLL(f"libcublas.so.{str(torch.version.cuda).split('.')[0]}")  # PyTorch has loaded it; this finds the same one
    held = _handles.__dict__.setdefault("by_card", {})
    at = lambda t: ctypes.c_void_p(t.data_ptr())
    alpha, beta = ctypes.c_float(factor), ctypes.c_float(keep)
    with torch.cuda.device(a.device):
        if a.device.index not in held:  # its stream is the card's default, which PyTorch's work goes to as well
            held[a.device.index] = ctypes.c_void_p()
            if status := _library.cublasCreate_v2(ctypes.byref(held[a.device.index])):
                raise RuntimeError(f"cublasCreate: status {status}")
        # cuBLAS counts by columns, so it is told the transposes: out' = b' a'
        status = _library.cublasGemmEx(held[a.device.index], int(turn_b), int(turn_a), columns, rows, inner, ctypes.byref(alpha), at(b), FP16, b.shape[1], at(a), FP16, a.shape[1],
                                       ctypes.byref(beta), at(out), FP32, columns, COMPUTE_FP32, DEFAULT)
    if status:
        raise RuntimeError(f"cublasGemmEx: status {status}")
    return out


class Tape(Protocol):
    def add(self, x: Tensor, d: Tensor) -> None: ...


class Through(torch.autograd.Function):
    """y = x W', and on the way back a note of what was read and what was sent back."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, tape: Tape | None) -> Tensor:
        flat = x.flatten(0, -2).to(weight.dtype)
        ctx.save_for_backward(flat)
        ctx.weight, ctx.tape = weight, tape
        return product(flat, weight, turn_b=True).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx: Any, d: Tensor) -> tuple[Tensor, None, None]:
        (flat,) = ctx.saved_tensors
        shape, d = d.shape[:-1], d.flatten(0, -2)
        if ctx.tape is not None:
            ctx.tape.add(flat, d)
        size = d.abs().amax(-1, keepdim=True).clamp(min=1e-30) if flat.dtype == torch.half else 1.0
        return (product((d / size).to(flat.dtype), ctx.weight) * size).view(*shape, -1), None, None


@dataclass(frozen=True)
class Matrix:
    """What one call of `linear` multiplies with: a parameter [rows, columns], or one expert of a bank."""

    parameter: str
    expert: int | None = None

    def __str__(self) -> str:
        return self.parameter if self.expert is None else f"{self.parameter}[{self.expert}]"


class Watch(TorchFunctionMode):
    """Every `linear` of the code inside goes through `Through`; `tape` is asked for each matrix that belongs to the model."""

    def __init__(self, parameters: dict[str, Tensor], tape: Callable[[Matrix, Tensor], Tape | None]):
        super().__init__()
        self.at = {p.data_ptr(): (name, p) for name, p in parameters.items() if p.ndim >= 2}
        self.banks = [(p.data_ptr(), p.data_ptr() + p.nbytes, name, p) for name, p in parameters.items() if p.ndim == 3]
        self.tape = tape

    def which(self, weight: Tensor) -> Matrix | None:
        name, p = self.at.get(weight.data_ptr(), ("", weight))
        if name and p.shape == weight.shape:
            return Matrix(name)
        for start, stop, name, p in self.banks:
            if start <= weight.data_ptr() < stop and weight.shape == p.shape[1:]:
                return Matrix(name, (weight.data_ptr() - start) // (p.nbytes // len(p)))
        return None

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if func is not nn.functional.linear:
            return func(*args, **(kwargs or {}))
        given: tuple[Any, ...] = (*args, *(kwargs or {}).values(), None)
        x, weight, bias = given[:3]
        matrix = self.which(weight)
        y = Through.apply(x, weight, self.tape(matrix, weight) if matrix else None)
        return y if bias is None else y + bias


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- the model


@dataclass(frozen=True)
class Part:
    """Rows `start` to `stop` of a live matrix are the matrix `name` of the files."""

    name: str
    start: int
    stop: int


@dataclass
class Call:
    """One batch of texts on its way: its words, what the next layer reads, and what the model hands each layer beside that."""

    tokens: Tensor
    hidden: Tensor
    beside: list[tuple[tuple[Any, ...], dict[str, Any]]] = field(default_factory=list)


SPENT: dict[tuple[str, int | None], float] = {}  # seconds in each layer, by what was done there: rehearse.py asks for them


@contextmanager
def spent(what: str, number: int | None, device: torch.device) -> Iterator[None]:
    begin = time.perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    SPENT[what, number] = SPENT.get((what, number), 0.0) + time.perf_counter() - begin


class Stop(Exception):
    """The last layer has been told what it needs; the rest of the model's forward is not wanted yet."""


def same(a: Any, b: Any) -> bool:
    if isinstance(a, Tensor):
        return isinstance(b, Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a is b or bool(a == b)


class Walk:
    """The model on one device. Without a layer in it, it holds the words' table, the last norm and the head.

    `fast` keeps the matrices in FP16 on a card and all sums in FP32. `empty` reads no weight at all: only which there are, and to which layer each belongs.
    """

    def __init__(self, folder: str | Path, source: Source, device: str = "cpu", fast: bool = False, empty: bool = False):
        self.device, self.fast, self.source = torch.device(device), fast, source
        if fast and self.device.type != "cuda":
            raise ValueError("--fast needs a card: only its tensor cores have products of FP16 with sums in FP32")
        config = AutoConfig.from_pretrained(folder, trust_remote_code=False)
        if hasattr(config, "quantization_config"):
            del config.quantization_config  # the reader above has undone it
        config._experts_implementation = "eager"
        with torch.device("meta"):
            self.model = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=False).eval()
        self.model.requires_grad_(False)
        self.buffers()
        decoder = self.model.get_decoder()
        depth = config.get_text_config().num_hidden_layers
        lists = [(name, m) for name, m in decoder.named_modules() if isinstance(m, nn.ModuleList) and len(m) == depth and "." not in name]
        if len(lists) != 1:
            raise ValueError(f"{type(self.model).__name__}: {len(lists)} lists of {depth} layers in its decoder, one is needed")
        self.layers: nn.ModuleList = lists[0][1]
        inside = {id(m): name for name, m in self.model.named_modules()}
        self.root, self.path = inside[id(decoder)], inside[id(self.layers)]
        self.forwards = [layer.forward for layer in self.layers]
        self.in_tuple = False
        self.where = self.sort_names()
        if empty:
            return
        self.dyed: dict[tuple[str, ...], dict[Matrix, list[Part]]] = {}
        self.put(self.where[None], None)
        self.model.tie_weights()
        self.model.requires_grad_(False)  # the loader makes new parameters
        self.head = self.model.get_output_embeddings()
        if fast:
            self.head.weight = nn.Parameter(self.head.weight.half(), requires_grad=False)
        self.table = self.model.get_input_embeddings()

    def buffers(self) -> None:
        """Tables the code makes for itself, such as the turns of the positions, are made on the device by the model's own rule."""
        for module in self.model.modules():
            for name, buffer in module._buffers.items():
                if buffer is not None and buffer.is_meta:
                    module._buffers[name] = torch.full_like(buffer, 0, device=self.device)
        for module in self.model.modules():
            module._is_hf_initialized = False
        with torch.no_grad():
            self.model.initialize_weights()

    def mapping(self) -> list[Any]:
        return get_model_conversion_mapping(self.model)

    def sort_names(self) -> dict[int | None, list[str]]:
        """Which weights of the files belong to which layer; those of the decoder and the head outside its layers under None. The rest (eyes, ears, drafters) is not read."""
        mapping, state = self.mapping(), self.model.state_dict()
        renamings, converters = [one for one in mapping if isinstance(one, WeightRenaming)], [one for one in mapping if isinstance(one, WeightConverter)]
        head = next(name for name, m in self.model.named_modules() if m is self.model.get_output_embeddings())
        where: dict[int | None, list[str]] = {number: [] for number in range(len(self.layers))} | {None: []}
        self.unread: list[str] = []
        for name in self.source.names:
            live, _ = rename_source_key(name, renamings, converters, self.model.base_model_prefix, state)
            number = re.match(re.escape(self.path) + r"\.(\d+)\.", live)
            if live not in state:
                self.unread.append(name)
            elif number:
                where[int(number[1])].append(name)
            elif live.startswith((self.root + ".", head + ".")):
                where[None].append(name)
            else:
                self.unread.append(name)
        return where

    def convert(self, state: dict[str, Tensor], device: torch.device) -> None:
        load = LoadStateDictConfig(device_map={"": device}, dtype=torch.float32, weight_mapping=self.mapping())
        told, _ = convert_and_load_state_dict_in_model(self.model, state, load)
        if told.error_msgs or told.conversion_errors or told.mismatched_keys or told.unexpected_keys:
            raise ValueError(f"weights that do not fit the model: {told.error_msgs or told.conversion_errors or told.mismatched_keys or told.unexpected_keys}")

    def put(self, names: list[str], number: int | None) -> dict[str, Tensor]:
        """Reads the weights of a layer into it. All its parameters by name."""
        self.convert({name: self.source.tensor(name) for name in names}, self.device)
        if number is None:
            return {}
        layer = self.layers[number]
        missing = [name for name, p in layer.named_parameters() if p.is_meta]
        if missing:
            raise ValueError(f"layer {number}: the files have no weights for {missing}")
        for module in layer.modules():
            for name, p in module._parameters.items():
                if p is not None:
                    module._parameters[name] = nn.Parameter(p.half() if self.fast and p.ndim >= 2 else p, requires_grad=False)
        return dict(layer.named_parameters())

    def take(self, number: int) -> None:
        for module in self.layers[number].modules():
            for name, p in module._parameters.items():
                if p is not None:
                    module._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=False)

    @contextmanager
    def layer(self, number: int, what: str = "forward") -> Iterator[dict[str, Tensor]]:
        with spent(what, number, self.device):
            yield self.put(self.where[number], number)
            self.take(number)

    def parts(self, number: int) -> dict[Matrix, list[Part]]:
        """Which matrices of the files lie where in the live ones. Found with a dye: every weight is loaded as its own number, and read back. Once for all layers of a kind."""
        mark = f".{number}."
        names = tuple(name.replace(mark, ".#.", 1) for name in self.where[number])
        if names not in self.dyed:
            self.dyed[names] = {matrix: [Part(part.name.replace(mark, ".#.", 1), part.start, part.stop) for part in some] for matrix, some in self.dye(number).items()}
        return {matrix: [Part(part.name.replace(".#.", mark, 1), part.start, part.stop) for part in some] for matrix, some in self.dyed[names].items()}

    def dye(self, number: int) -> dict[Matrix, list[Part]]:
        plain = {name: self.source.tensor(name) for name in self.where[number]}
        dyes, start = {}, 1
        for name, w in plain.items():
            if w.ndim == 2:
                dyes[name] = (start, w.shape)
                plain[name] = torch.arange(start, start + w.numel(), dtype=torch.double).view(w.shape)
                start += w.numel()
        kept = {}
        for module in self.layers[number].modules():
            for name, p in module._parameters.items():
                if p is not None:
                    kept[module, name] = p
                    module._parameters[name] = nn.Parameter(torch.empty(p.shape, dtype=torch.double, device="meta"), requires_grad=False)
        self.convert(plain, torch.device("cpu"))
        live = {name: p.data for name, p in self.layers[number].named_parameters()}
        for (module, name), p in kept.items():
            module._parameters[name] = p
        out: dict[Matrix, list[Part]] = {}
        for name, (first, (rows, columns)) in dyes.items():
            for parameter, whole in live.items():
                bank = whole if whole.ndim == 3 else whole[None]
                if whole.ndim not in (2, 3) or bank.shape[-1] != columns:
                    continue
                at = (bank[..., 0] == first).nonzero()
                if len(at) == 1:
                    expert, row = at[0].tolist()
                    there = bank[expert, row : row + rows]
                    if there.numel() == rows * columns and torch.equal(there.flatten(), torch.arange(first, first + rows * columns, dtype=torch.double)):
                        out.setdefault(Matrix(parameter, expert if whole.ndim == 3 else None), []).append(Part(name, row, row + rows))
        return {matrix: sorted(some, key=lambda part: part.start) for matrix, some in out.items()}

    # ------------------------------------------------------------------------------------------------------------------------------------------------------------- walking

    @contextmanager
    def instead(self, forward: Callable[[int], Callable[..., Any]]) -> Iterator[None]:
        for number, layer in enumerate(self.layers):
            layer.forward = forward(number)
        try:
            yield
        finally:
            for layer in self.layers:
                del layer.forward

    def begin(self, tokens: Tensor, rows: int) -> list[Call]:
        """What the first layer reads, for every batch of `rows` texts of `tokens` [texts, length]; what is the same for all batches is held once."""
        calls: list[Call] = []
        for some in tokens.split(rows):
            call = Call(some, torch.empty(0))

            def note(number: int) -> Callable[..., Any]:
                def forward(hidden: Tensor, *args: Any, **more: Any) -> Any:
                    if number == 0:
                        call.hidden = hidden.cpu()
                    before = calls[0].beside[number] if calls else None
                    call.beside.append(before if before is not None and same(before, (args, more)) else (args, more))
                    if number == len(self.layers) - 1:
                        raise Stop
                    return (hidden,) if self.in_tuple else hidden
                return forward

            with self.instead(note), torch.no_grad():
                try:
                    self.model(input_ids=some.to(self.device), use_cache=False)
                except Stop:
                    pass
            if len(call.beside) != len(self.layers):
                raise ValueError(f"the model called {len(call.beside)} of its {len(self.layers)} layers")
            calls.append(call)
        return calls

    def step(self, number: int, call: Call, hidden: Tensor) -> Tensor:
        args, more = call.beside[number]
        made = self.forwards[number](hidden, *args, **more)
        out: Tensor = made[0] if isinstance(made, tuple) else made
        if not bool(out.isfinite().all()):
            raise ArithmeticError(f"layer {number} gives what is no number" + (": try without --fast" if self.fast else ""))
        return out

    @torch.no_grad()
    def forward(self, number: int, calls: list[Call]) -> None:
        """All batches through one layer."""
        with self.layer(number) as parameters, Watch(parameters, lambda matrix, weight: None):
            for call in calls:
                call.hidden = self.step(number, call, call.hidden.to(self.device)).cpu()

    def scores(self, hidden: Tensor, watch: Callable[[Matrix, Tensor], Tape | None] = lambda matrix, weight: None) -> Tensor:
        """What the model makes of its last layer's output [places, wide]: scores of the next word [places, words]."""
        hidden = hidden.to(self.device)[None]
        give = lambda number: lambda x, *args, **more: (hidden,) if self.in_tuple else hidden
        with self.instead(give), Watch({"head": self.head.weight}, watch):
            logits: Tensor = self.model(input_ids=torch.zeros(hidden.shape[:2], dtype=torch.long, device=self.device), use_cache=False).logits[0]
        return logits.float()

    def words(self, tokens: Tensor, back: Tensor) -> Tensor:
        """What is sent back to the rows of the words' table [texts, length, wide], if `back` is sent back to what the first layer reads."""
        read: list[Tensor] = []

        class Table(TorchFunctionMode):
            def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
                y = func(*args, **(kwargs or {}))
                if func is nn.functional.embedding:
                    read.append(y.requires_grad_())
                return y

        def first(number: int) -> Callable[..., Any]:
            def forward(hidden: Tensor, *args: Any, **more: Any) -> Any:
                hidden.backward(back.to(hidden))
                raise Stop
            return forward

        with self.instead(first), torch.enable_grad(), Table():
            try:
                self.model(input_ids=tokens.to(self.device), use_cache=False)
            except Stop:
                pass
        if len(read) != 1 or read[0].grad is None:
            raise ValueError(f"the model reads {len(read)} tables of words; one is understood")
        return read[0].grad

    @torch.no_grad()
    def prove(self, tokens: Tensor) -> float:
        """The walk against the model's own forward on a few words, its layers read as they are called. The largest difference of a score; raises if it is not small."""
        some = tokens[:1, :48]

        def lazy(number: int) -> Callable[..., Any]:
            def forward(*args: Any, **more: Any) -> Any:
                with self.layer(number, "prove") as parameters, Watch(parameters, lambda matrix, weight: None):
                    out = self.forwards[number](*args, **more)
                self.in_tuple = isinstance(out, tuple)
                return out
            return forward

        with self.instead(lazy), Watch({"head": self.head.weight}, lambda matrix, weight: None):
            want = self.model(input_ids=some.to(self.device), use_cache=False).logits[0].float()
        calls = self.begin(some, 1)
        for number in range(len(self.layers)):
            self.forward(number, calls)
        got = self.scores(calls[0].hidden[0])
        off = float((got - want).abs().max())
        if not off <= 1e-3 * float(want.abs().max()):
            raise ArithmeticError(f"layer by layer this model gives other scores than in one piece (off by {off:.3g}): its layers share more than what they hand on")
        return off
