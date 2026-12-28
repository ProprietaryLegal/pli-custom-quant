"""Model boundaries. Run the same fitting code on captured layers or a live CPU model."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
from numpy.typing import NDArray
from precision import Array, Unit, require


@dataclass(frozen=True)
class Layout:
    layers: int
    experts: int
    top: int
    width: int
    hidden: int

    def __post_init__(self) -> None:
        require(all(type(n) is int and n > 0 for n in vars(self).values())
                and self.top <= self.experts, "inconsistent layout")

    def keys(self) -> list[tuple[int, int]]:
        return [(l, e) for l in range(self.layers) for e in range(self.experts)]


@dataclass(frozen=True)
class Routes:
    x: Array
    ids: NDArray[np.int32]
    weights: Array

    def check(self, spec: Layout) -> None:
        require(self.x.shape == (len(self.x), spec.width) and len(self.x) > 0
                and self.ids.shape == self.weights.shape == (len(self.x), spec.top)
                and self.ids.dtype.kind in "iu" and np.all((self.ids >= 0) & (self.ids < spec.experts))
                and np.all(np.diff(np.sort(self.ids, axis=1).astype(np.int64), axis=1) > 0)
                and np.isfinite(self.x).all() and np.isfinite(self.weights).all()
                and np.all(self.weights >= 0) and np.all(self.weights.sum(axis=1) > 0), "bad routing rows")

    def own(self, expert: int) -> Array:
        return np.asarray(((self.ids == expert) * self.weights).sum(axis=1), np.float32)


Capture = Callable[[int, Routes], None]


class Network(Protocol):
    layout: Layout
    identity: str
    fixed: int
    def get(self, layer: int, expert: int) -> Unit: ...
    def put(self, layer: int, expert: int, value: Unit) -> None: ...
    def panel_input(self, text: str) -> tuple[list[int], int]: ...
    def run(self, text: str, capture: Capture | None = None) -> Array: ...


class Toy:
    """Deterministic, untrained byte-input network. Two residual layers, with or without routing."""
    def __init__(self, dense: bool) -> None:
        self.layout = Layout(2, 1 if dense else 4, 1 if dense else 2, 32, 32)
        self.identity = "toy-linear-v1" if dense else "toy-moe-v1"
        rng = np.random.default_rng(42)

        def mat(n: int) -> Array:
            return (rng.standard_normal((n, 32)) / 6).astype(np.float32)

        self.table, self.head = mat(32), mat(32)
        self.gates = [] if dense else [mat(4), mat(4)]
        self.fixed = sum(w.nbytes for w in [self.table, self.head, *self.gates])
        self.units = {k: Unit(tuple(mat(32) for _ in range(1 if dense else 3))) for k in self.layout.keys()}

    def get(self, layer: int, expert: int) -> Unit:
        return self.units[layer, expert]

    def put(self, layer: int, expert: int, value: Unit) -> None:
        self.units[layer, expert] = value

    def panel_input(self, text: str) -> tuple[list[int], int]:
        return [b % 32 for b in text.encode()], len(self.head)

    def run(self, text: str, capture: Capture | None = None) -> Array:
        x = self.table[np.frombuffer(text.encode(), dtype=np.uint8) % 32]
        x = np.asarray(x + .5 * np.vstack((np.zeros_like(x[:1]), x[:-1])), np.float32)
        for l in range(self.layout.layers):
            if self.gates:
                scores = x @ self.gates[l].T
                ids = np.argsort(-scores, axis=1)[:, :self.layout.top].astype(np.int32)
                g = np.exp(np.take_along_axis(scores, ids, axis=1))
            else:
                ids = np.zeros((len(x), 1), np.int32)
                g = np.ones((len(x), 1), np.float32)
            rows = Routes(x, ids, g / g.sum(axis=1, keepdims=True))
            if capture:
                capture(l, rows)
            y = sum(rows.own(e)[:, None]*self.get(l, e).forward(x) for e in range(self.layout.experts))
            x = np.asarray(np.tanh(x + y), np.float32)
        return np.asarray(x @ self.head.T, np.float32)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Mixtral:
    """Local Transformers Mixtral with fused experts. The captured weights are the ones actually applied."""
    def __init__(self, directory: Path) -> None:
        self.torch = importlib.import_module("torch")
        hf = importlib.import_module("transformers")
        cfg = json.loads((directory/"config.json").read_text())
        require(cfg["model_type"] == "mixtral" and cfg["hidden_act"] == "silu", "expected Mixtral SiLU")
        self.layout = Layout(*(cfg[k] for k in ("num_hidden_layers", "num_local_experts",
                              "num_experts_per_tok", "hidden_size", "intermediate_size")))
        files = sorted([*directory.glob("*.safetensors"), *directory.glob("*.json"), *directory.glob("*.model")])
        require(any(f.suffix == ".safetensors" for f in files), "missing safetensors")
        self.identity = hashlib.sha256(json.dumps([(p.name, digest(p)) for p in files]).encode()).hexdigest()
        self.tokenizer = hf.AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = hf.AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=self.torch.float32, experts_implementation="eager").eval()
        self.layers = self.model.model.layers
        self.fixed = sum(p.numel()*p.element_size() for p in self.model.parameters())
        for l in range(self.layout.layers):
            bank = self.layers[l].mlp.experts
            for p in (bank.gate_up_proj, bank.down_proj):
                self.fixed -= p.numel()*p.element_size()
            require(self.get(l, 0).matrices[0].shape == (self.layout.hidden, self.layout.width),
                    "Mixtral shape mismatch")

    def get(self, layer: int, expert: int) -> Unit:
        bank = self.layers[layer].mlp.experts
        a, b = bank.gate_up_proj[expert].detach().chunk(2, dim=0)
        return Unit((a.numpy(), b.numpy(), bank.down_proj[expert].detach().numpy()))

    def put(self, layer: int, expert: int, value: Unit) -> None:
        a, b, c = value.matrices
        bank = self.layers[layer].mlp.experts
        with self.torch.no_grad():
            bank.gate_up_proj[expert].copy_(self.torch.from_numpy(np.vstack((a, b))))
            bank.down_proj[expert].copy_(self.torch.from_numpy(c))

    def panel_input(self, text: str) -> tuple[list[int], int]:
        ids = self.tokenizer(text, return_tensors="pt")["input_ids"][0].tolist()
        require(len(ids) <= self.model.config.max_position_embeddings, "text exceeds checkpoint context")
        return ids, int(self.model.config.vocab_size)

    def run(self, text: str, capture: Capture | None = None) -> Array:
        def hook(l: int) -> Callable[..., None]:
            def collect(module: Any, args: tuple[Any, ...]) -> None:
                x, indices, gates = args
                if capture:
                    capture(l, Routes(x.numpy().copy(), indices.int().numpy(), gates.float().numpy()))
            return collect

        inputs = self.tokenizer(text, return_tensors="pt")
        require(inputs["input_ids"].shape[1] <= self.model.config.max_position_embeddings,
                "text exceeds checkpoint context")
        handles = []
        try:
            if capture:
                for l, layer in enumerate(self.layers):
                    handles.append(layer.mlp.experts.register_forward_pre_hook(hook(l)))
            with self.torch.inference_mode():
                output = self.model(**inputs, use_cache=False).logits[0]
                return np.asarray(output.float().numpy(), np.float32)
        finally:
            for handle in handles:
                handle.remove()


# DeepSeek checkpoint adapter adapted from PLI Labs' DeepSeek Megaspeed Honeypot V-8 convert/experts/encode.py.
class DeepSeek41:
    """Original MXFP4, one expert at a time. Use the original engine to produce named layer rows."""
    layout = Layout(40, 384, 6, 5120, 2304)
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)

    def __init__(self, directory: Path) -> None:
        self.root = directory.resolve()
        self.index = json.loads((self.root/"model.safetensors.index.json").read_text())["weight_map"]

    def raw(self, key: str) -> NDArray[np.uint8]:
        path = (self.root / self.index[key]).resolve()
        require(path.is_relative_to(self.root), "outside checkpoint")
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            require(0 < n <= 100_000_000, "bad safetensors header")
            desc = json.loads(f.read(n))[key]
            start, end = desc["data_offsets"]
            require(0 <= start < end and end-start == int(np.prod(desc["shape"])), "expected byte tensor")
            f.seek(8+n+start)
            return np.frombuffer(f.read(end-start), dtype=np.uint8).reshape(desc["shape"])

    @classmethod
    def expand(cls, codes: NDArray[np.uint8], scales: NDArray[np.uint8]) -> Array:
        require(codes.ndim == 2 and codes.shape == (len(scales), scales.shape[1]*16)
                and np.all(scales < 255), "MXFP4 shape or reserved scale")
        out = np.empty((len(codes), 2*codes.shape[1]), np.float32)
        out[:, ::2], out[:, 1::2] = cls.levels[codes & 15], cls.levels[codes >> 4]
        out *= np.exp2(scales.astype(np.float32)-127).repeat(32, axis=1)
        return out

    def get(self, layer: int, expert: int) -> Unit:
        def read(name: str) -> Array:
            p = f"layers.{layer}.ffn.experts.{expert}.{name}."
            return self.expand(self.raw(p+"weight"), self.raw(p+"scale"))
        result = Unit(tuple(read(m) for m in ("w1", "w3", "w2")), 10.)
        require(result.matrices[0].shape == (self.layout.hidden, self.layout.width), "wrong checkpoint")
        return result


def self_test() -> None:
    codes = np.full((1, 16), 0xB2, np.uint8)
    np.testing.assert_array_equal(DeepSeek41.expand(codes, np.array([[128]], np.uint8)), [[2., -3.]*16])
    assert len(DeepSeek41.layout.keys()) == 15360
    r = Routes(np.ones((2, 2), np.float32), np.array([[1, 0], [0, 2]], np.int32),
               np.array([[.75, .25], [.5, .5]], np.float32))
    r.check(Layout(1, 3, 2, 2, 2))
    np.testing.assert_array_equal(r.own(1), [.75, 0.])
    print("adapters OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", required=True)
    p.parse_args()
    self_test()
