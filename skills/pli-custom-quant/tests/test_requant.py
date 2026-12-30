# SPDX-License-Identifier: Apache-2.0
"""python3 -m unittest test_requant    On a processor alone, without network. What is expected comes from the forms' definitions, from trying every way there is, from
Transformers' own whole model, from a published file and from changing a model and measuring. A card's program is tried if ROUNDING_SO names it, the whole way on a card if REQUANT_CARD
names that."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import engine
import gauge
import judge
import others
import rehearse
import requant
import texts as sets
import trials
from checkpoint import tied_heads
from fourbit import FORMS, LEVELS, MXFP4, NVFP4, Blocks, code_value, codes_of, eight, int8, nearest_code, searched, spoiled
from make import budget, choose, joined
from prices import Squares, average, fed, folded, held_by, limit_of, show_loud, told_by, unfolded
from rounding import OnCard, cost, halves, in_torch, rounded
from walk import Checkpoint, Walk

SMALL = dict(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, head_dim=16,
             tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)
EXPERTS = SMALL | dict(num_experts=6, num_experts_per_tok=2, moe_intermediate_size=64, decoder_sparse_step=1, mlp_only_layers=[])
KINDS: dict[str, dict[str, Any]] = {
    "qwen3": SMALL,
    "llama": SMALL | dict(tie_word_embeddings=True),
    "gemma3_text": SMALL | dict(num_hidden_layers=3, sliding_window=8, layer_types=["sliding_attention", "sliding_attention", "full_attention"], query_pre_attn_scalar=16, tie_word_embeddings=True),
    "mixtral": SMALL | dict(num_local_experts=4, num_experts_per_tok=2),
    "qwen3_moe": EXPERTS,
    "deepseek_v3": {k: v for k, v in SMALL.items() if k != "head_dim"} | dict(n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, moe_intermediate_size=32, first_k_dense_replace=1,
                                                                              kv_lora_rank=16, q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8, n_group=1, topk_group=1),
}


def model_in(folder: Path, kind: str, seed: int = 1) -> Path:
    """A small model with weights by chance, in files under its maker's names."""
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, **KINDS[kind]), dtype=torch.float32)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim > 1:
                p.normal_(std=1.0 if "embed" in name else 1.5 / p.shape[-1] ** 0.5)
    model.save_pretrained(folder / kind)
    return folder / kind


def words(rows: int = 6, length: int = 40, seed: int = 2) -> torch.Tensor:
    return torch.randint(3, 96, (rows, length), generator=torch.Generator().manual_seed(seed))


def texts_in(path: Path, tokens: torch.Tensor, kinds: list[str] | None = None, *homes: str) -> Path:
    save_file({"tokens": tokens.int(), "counted": torch.ones_like(tokens, dtype=torch.uint8)}, path)
    path.with_suffix(".json").write_text(json.dumps({"kinds": kinds or ["prose"] * len(tokens), "collections": homes or [path.stem]}))
    return path


def broken_off(path: Path, text: str) -> None:
    """Path.write_text on a disk that is full after half of it."""
    with path.open("w") as file:
        file.write(text[: len(text) // 2])
    raise OSError("no space left on device")


def tool(*words_: object) -> tuple[int, str]:
    """requant.py as a person calls it: its exit code and what it says."""
    said = io.StringIO()
    status: Any = 0
    with mock.patch.object(sys, "argv", ["requant.py", *map(str, words_)]), contextlib.redirect_stdout(said):
        try:
            requant.main()
        except SystemExit as e:
            status = e.code or 0
    return status, said.getvalue()


def square(n: int, seed: int) -> torch.Tensor:
    """A square as real inputs make it: a few loud directions, many quiet ones."""
    dice = torch.Generator().manual_seed(seed)
    turn = torch.linalg.qr(torch.randn(n, n, generator=dice))[0]
    x = torch.randn(4 * n, n, generator=dice) * torch.logspace(0, -2, n) @ turn
    return x.T @ x


class Forms(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_scales(self) -> None:
        """OCP: E4M3 has 448 as its largest number and 2^-6 as its smallest normal one; PyTorch reads the bytes the same way. A scale of MXFP4 is 2^(byte - 127)."""
        self.assertEqual((NVFP4.scales[0], NVFP4.scales[-1]), (2.0**-6, 448.0))
        bytes_ = torch.arange(NVFP4.first, NVFP4.first + len(NVFP4.scales), dtype=torch.uint8)
        self.assertEqual(bytes_.view(torch.float8_e4m3fn).float().tolist(), list(NVFP4.scales))
        self.assertEqual(MXFP4.scales[127 - MXFP4.first], 1.0)

    def test_codes(self) -> None:
        self.assertEqual(nearest_code(torch.tensor([0, 0.24, 0.25, 0.26, 0.75, 1.25, 2.5, 3.5, 5.0, 5.1, 99, -0.2, -0.6, -6])).tolist(), [0, 0, 0, 1, 2, 2, 4, 6, 6, 7, 7, 0, 9, 15])
        x = torch.randn(1000) * 3
        best = (x.abs()[:, None] - torch.tensor(LEVELS)).abs().min(1).values
        self.assertTrue(torch.allclose((code_value(nearest_code(x)) - x).abs(), best))

    def test_plain_rules(self) -> None:
        weight = torch.randn(8, 64) * 0.02
        for form, bias in ((NVFP4, None), (MXFP4, 127)):
            made = searched(weight, form=form, plain=True)
            largest = weight.view(8, -1, form.group).abs().amax(-1)
            if bias:  # OCP: the block's exponent is that of its largest number less the code's largest exponent, 2
                self.assertTrue(torch.equal(made.scales.float() - bias, torch.floor(torch.log2(largest)) - 2))
            else:  # the makers: a block's largest weight on level 6
                want = (largest / 6 / made.matrix_scale).clamp(2.0**-6, 448).to(torch.float8_e4m3fn).view(torch.uint8)
                self.assertTrue(torch.equal(made.scales, want))

    def test_the_search_finds_the_best_scale_there_is(self) -> None:
        weight, heavy = torch.randn(4, 64) * 0.02 * torch.rand(4, 1).exp(), torch.rand(64)
        for form in FORMS.values():
            made = searched(weight, heavy, form=form)
            error = lambda dense: ((dense - weight).square() * heavy).view(4, -1, form.group).sum(-1)
            best = torch.full((4, 64 // form.group), torch.inf)
            for scale in form.scales:
                unit = scale * made.matrix_scale
                best = torch.minimum(best, error(code_value(nearest_code(weight / unit)) * unit))
            self.assertTrue(torch.allclose(error(made.dense()), best, rtol=1e-4), form.name)
            self.assertLessEqual(float(best.sum()), float(error(searched(weight, form=form, plain=True).dense()).sum()))

    def test_files(self) -> None:
        """Two codes a byte, the even column in the low half; read back as written, whatever the form."""
        weight = torch.randn(4, 64)
        with tempfile.TemporaryDirectory() as folder:
            made = {"a": searched(weight), "b": searched(weight, form=MXFP4), "c": eight(weight)}
            save_file({key: value.contiguous() for name, one in made.items() for key, value in one.published(name).items()}, f"{folder}/model.safetensors")
            held = Checkpoint(folder)
            self.assertEqual(held.names, ["a.weight", "b.weight", "c.weight"])
            for name, one in made.items():
                self.assertTrue(torch.equal(held.tensor(f"{name}.weight"), one.dense()), name)
            packed, codes = held.raw("a.weight"), made["a"].codes
            self.assertEqual(int(packed[0, 0]), int(codes[0, 0]) + 16 * int(codes[0, 1]))
            self.assertTrue(torch.equal(codes_of(packed), codes))
            save_file({"d.weight": torch.zeros(4, 4, dtype=torch.uint8), "d.weight_scale": torch.ones(4)}, f"{folder}/model.safetensors")
            with self.assertRaisesRegex(ValueError, "does not know"):
                Checkpoint(folder).tensor("d.weight")

    def test_whole_numbers(self) -> None:
        """The plain rule: the largest weight of a row is 127 or -127, and no weight is farther off than half a step. The search leaves no more error than any of its scales. A file has them
        as whole numbers, or as compressed-tensors packs them: four in 32 bits, the first lowest, each with 128 added."""
        weight, heavy = torch.randn(6, 32) * torch.rand(6, 1), torch.rand(32)
        plain, best = int8(weight, plain=True), int8(weight, heavy)
        self.assertEqual(plain.values.abs().amax(1).tolist(), [127] * 6)
        self.assertTrue(bool(((plain.dense() - weight).abs() <= plain.scales.float() * 0.505).all()))  # BF16 has the scale within a two hundred and fiftieth
        error = lambda dense: ((dense - weight).square() * heavy).sum(1)
        for share in (0.7, 0.8, 0.9, 1.0):
            scale = (weight.abs().amax(1, keepdim=True) / 127 * share).bfloat16().float()
            self.assertTrue(bool((error(best.dense()) <= error((weight / scale).round().clamp(-127, 127) * scale) * (1 + 1e-5)).all()))
        packed = {"a.weight_packed": torch.tensor([129 + 127 * 256 + 255 * 65536 + 1 * 2**24, 128 + 128 * 256 + 128 * 65536 + 193 * 2**24], dtype=torch.long).to(torch.uint32).view(torch.int32).view(1, 2),
                  "a.weight_scale": torch.tensor([[0.5]], dtype=torch.bfloat16), "a.weight_shape": torch.tensor([1, 8])}
        with tempfile.TemporaryDirectory() as folder:
            save_file(packed | best.published("b"), f"{folder}/model.safetensors")
            held = Checkpoint(folder)
            self.assertEqual(sorted(held.names), ["a.weight", "b.weight"])
            self.assertEqual(held.tensor("a.weight").tolist(), [[0.5, -0.5, 63.5, -63.5, 0, 0, 0, 32.5]])
            self.assertTrue(torch.equal(held.tensor("b.weight"), best.dense()))

    def test_llm_compressor_divides_by_the_matrix_scale(self) -> None:
        """compressed-tensors, nvfp4-pack-quantized: weight = code x scale / weight_global_scale. Code 7 is 6, byte 0x38 is 1.0."""
        with tempfile.TemporaryDirectory() as folder:
            save_file({"a.weight_packed": torch.full((1, 8), 0xF7, dtype=torch.uint8), "a.weight_scale": torch.tensor([[0x38]], dtype=torch.uint8).view(torch.float8_e4m3fn),
                       "a.weight_global_scale": torch.tensor([4.0])}, f"{folder}/model.safetensors")
            self.assertEqual(Checkpoint(folder).tensor("a.weight").tolist(), [[1.5, -1.5] * 8])


class Rounding(unittest.TestCase):
    def setUp(self) -> None:
        self.weight = torch.randn(128, 96, generator=torch.Generator().manual_seed(1)) * 0.02
        self.into, self.out = square(96, 2), square(128, 3)

    def test_halves(self) -> None:
        for block in (16, 32):
            lower, between = halves(self.into, block, 0.01)
            damped = self.into + 0.01 * self.into.diagonal().mean() * torch.eye(96)
            self.assertTrue(torch.allclose(lower @ torch.block_diag(*between) @ lower.T, damped, rtol=1e-4, atol=1e-4 * float(damped.max())))
            for at in range(0, 96, block):
                self.assertTrue(torch.allclose(lower[at : at + block, at : at + block], torch.eye(block), atol=1e-5))
                self.assertEqual(float(lower[at : at + block, at + block :].abs().sum()), 0)

    def test_what_two_columns_have_in_common_is_shrunk(self) -> None:
        """The formula of KLDQ v4's page: 0.75 of the square, 0.25 of its diagonal, 0.05 of the mean diagonal on top. By hand: [[2, 1], [1, 4]] becomes [[2.15, 0.75], [0.75, 4.15]]."""
        lower, between = halves(torch.tensor([[2.0, 1.0], [1.0, 4.0]]), 1, 0.05, 0.25)
        self.assertTrue(torch.allclose(lower @ torch.block_diag(*between) @ lower.T, torch.tensor([[2.15, 0.75], [0.75, 4.15]])))
        firm = lambda square: 0.75 * square + 0.25 * torch.diag(square.diagonal())
        for given, by_hand in (({"shrink": 0.25}, (firm(self.into), self.out)), ({"shrink_out": 0.25}, (self.into, firm(self.out)))):
            self.assertTrue(torch.equal(rounded(self.weight, self.into, self.out, **given).codes, rounded(self.weight, *by_hand).codes), given)
        for form in FORMS.values():  # all of it taken off: nobody feels anybody, and what is left is the search
            got = rounded(self.weight, self.into, self.out, form=form, damp=0, damp_out=0, shrink=1, shrink_out=1, room=1.0, by=lambda *a: in_torch(*a, tries=99))
            self.assertTrue(torch.allclose(got.dense(), searched(self.weight, self.into.diagonal(), form=form).dense()), form.name)

    def test_each_side_known_costs_less(self) -> None:
        for form in FORMS.values():
            made = (searched(self.weight, form=form, plain=True), searched(self.weight, self.into.diagonal(), form=form), rounded(self.weight, self.into, None, form=form),
                    rounded(self.weight, self.into, self.out, form=form))
            plain, best, one, both = (cost(self.weight - m.dense(), self.into, self.out) for m in made)
            self.assertTrue(both < one < min(plain, best), (form.name, plain, best, one, both))
            self.assertGreaterEqual(int(made[-1].scales.min()), form.first)

    def test_with_nothing_to_carry_it_is_the_search(self) -> None:
        """If columns and rows do not feel each other, every block gets the best scale for itself."""
        for form in FORMS.values():
            got = rounded(self.weight, torch.eye(96), torch.eye(128), form=form, room=1.0, by=lambda *a: in_torch(*a, tries=99))
            self.assertTrue(torch.allclose(got.dense(), searched(self.weight, form=form).dense()), form.name)

    def test_two_weights_by_hand(self) -> None:
        """Two columns that always read the same: what one leaves out the other makes good. 0.7 + 0.7 is 1.4; each for itself rounds to 0.5 + 0.5, together to 0.5 + 1. Three
        weights nobody may touch, 6, 4 and 1, hold the scale at 1."""
        weight = torch.zeros(1, 16)
        weight[0, :2], weight[0, 13:] = 0.7, torch.tensor([1.0, 4.0, 6.0])
        into = torch.eye(16) * 1e-3
        into[:2, :2] = 1.0
        into[range(13, 16), range(13, 16)] = 1e4
        alone, both = searched(weight, into.diagonal(), scale=1.0), rounded(weight, into, None, scale=1.0, room=1.0, damp=1e-9)
        self.assertEqual(alone.dense()[0, :2].tolist(), [0.5, 0.5])
        self.assertEqual(float(both.dense()[0, :2].sum()), 1.5)

    @unittest.skipUnless(torch.cuda.is_available() and os.environ.get("ROUNDING_SO"), "ROUNDING_SO names rounding.cu compiled, and there is a card")
    def test_the_program_does_what_the_twin_does(self) -> None:
        weight, into, out = (x.cuda() for x in (torch.randn(256, 512) * 0.02, square(512, 8), square(256, 9)))
        program = OnCard(Path(os.environ["ROUNDING_SO"]))
        for form in FORMS.values():
            twin, mine = (rounded(weight, into, out, form=form, by=by) for by in (lambda *a: in_torch(*a, tries=99), program))
            self.assertAlmostEqual(cost(weight - mine.dense(), into, out) / cost(weight - twin.dense(), into, out), 1, delta=0.01)
            alone = [rounded(weight, torch.eye(512).cuda(), None, form=form, by=by).dense() for by in (lambda *a: in_torch(*a, tries=99), program)]
            self.assertTrue(torch.equal(*alone))


class LayerByLayer(unittest.TestCase):
    def test_against_the_whole_model(self) -> None:
        """Six families, dense and with experts: the scores of Transformers' own model, loaded whole, and every matrix of the files found in the live ones."""
        with tempfile.TemporaryDirectory() as folder:
            for kind in KINDS:
                at = model_in(Path(folder), kind)
                whole = AutoModelForCausalLM.from_pretrained(at, dtype=torch.float32).eval()
                walk = Walk(at, Checkpoint(at))
                with torch.no_grad():
                    want = whole(words()).logits
                    self.assertLess(walk.prove(words()), 1e-4, kind)
                    calls = walk.begin(words(), 4)
                    for number in range(len(walk.layers)):
                        walk.forward(number, calls)
                    got = torch.cat([torch.stack([walk.scores(h) for h in call.hidden]) for call in calls])
                self.assertLess(float((got - want).abs().max()), 1e-4 * float(want.abs().max()), kind)
                self.assertEqual(walk.unread, [], kind)
                for number, names in walk.where.items():
                    if number is not None:
                        found = {part.name for some in walk.parts(number).values() for part in some}
                        self.assertEqual(found, {name for name in names if len(walk.source.form(name)[1]) == 2}, kind)  # type: ignore[attr-defined]

    def test_a_missing_weight_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            at = model_in(Path(folder), "qwen3")
            held = load_file(at / "model.safetensors")
            del held["model.layers.1.mlp.up_proj.weight"]
            save_file(held, at / "model.safetensors")
            walk = Walk(at, Checkpoint(at))
            with self.assertRaisesRegex(ValueError, "no weights for"):
                walk.prove(words())


class Prices(unittest.TestCase):
    def test_they_foretell_the_divergence(self) -> None:
        """Every matrix of a dense model and of one with experts is changed a little, one at a time, and the divergence measured with Transformers' whole model. What a changed
        matrix does to a later router's choice no gradient sees: with experts only the last layer's own are held to it."""
        for kind in ("qwen3", "qwen3_moe"):
            with self.subTest(kind), tempfile.TemporaryDirectory() as folder:
                at, dice = model_in(Path(folder), kind), torch.Generator().manual_seed(5)
                tokens = words(48, 40)
                status, _ = tool("prices", "--model", at, "--texts", texts_in(Path(folder, "fit.safetensors"), tokens), "--out", f"{folder}/squares", "--rows", 16, "--every", 2, "--borrow", 0)
                self.assertEqual(status, 0)
                told = json.loads(Path(folder, "squares", "prices.json").read_text())
                whole = AutoModelForCausalLM.from_pretrained(at, dtype=torch.float32).eval()
                live = dict(whole.named_parameters())
                chances = lambda: whole(tokens).logits.double().log_softmax(-1)
                self.assertEqual(len(told["matrices"]), {"qwen3": 2 * 7 + 2, "qwen3_moe": 2 * (4 + 1 + 6 * 2) + 2}[kind])
                with torch.no_grad():
                    before, off = chances(), []
                    for one in told["matrices"]:
                        layer, key = one["layer"], one["matrix"]
                        held = load_file(Path(folder, "squares", "outside.safetensors" if layer is None else f"layer-{layer:03}.safetensors"))
                        squares = Squares.unpacked(held, key, "cpu")
                        name, _, expert = key.rstrip("]").partition("[")
                        p = live[{"head": "lm_head.weight", "table": "model.embed_tokens.weight"}.get(name, f"model.layers.{layer}.{name}")]
                        w = p[int(expert)] if expert else p
                        size = 0.01 * float(w.square().mean().sqrt())
                        found = foretold = 0.0
                        for _ in range(6):
                            error = torch.randn(w.shape, generator=dice) * size
                            w += error
                            found += float((before.exp() * (before - chances())).sum(-1).mean())
                            w -= error
                            foretold += cost(error, squares.into, squares.out) / (2 * squares.mass * told["places"])
                        if kind == "qwen3" or layer == 1 and expert and squares.reads >= 200:
                            off.append(foretold / found)
                            self.assertTrue(0.5 < foretold / found < 2, (kind, key, layer, foretold, found))
                    self.assertAlmostEqual(float(np.exp(np.mean(np.log(off)))), 1, delta=0.15)

    def test_it_says_from_how_many_places_a_column_learns(self) -> None:
        """A dense matrix of 100 columns has read 4,000 places: 40 for each. Of three experts of 50 columns, which read 100, 1,000 and 3,000, the middle one has 20. From twice the text
        it would have 40, as many as the dense one has now, and nothing is short. The table of words, read once a word and 1,000 columns wide, does not count."""
        matrix = lambda name, held, columns, reads: {"matrix": name, "parts": [[held, 0, 8]], "rows": 8, "columns": columns, "reads": reads}
        experts = [matrix(f"mlp.experts.up[{i}]", f"layers.0.mlp.experts.{i}.up.weight", 50, reads) for i, reads in enumerate((3000, 100, 1000))]
        told = {"matrices": [matrix("q", "layers.0.q.weight", 100, 4000), *experts, matrix("table", "words.weight", 1000, 4000)]}
        self.assertRegex(fed(told), r"a column of layers\.\*\.mlp\.experts\.\*\.up learns from 20 places, fewer than the 35")
        self.assertRegex(fed(told, 2), r"experts\.\*\.up learns from 40 places\.$")
        told["matrices"][1:4] = []
        self.assertRegex(fed(told), r"a column of layers\.\*\.q learns from 40 places\.$")

    def test_a_square_comes_back_from_its_triangle(self) -> None:
        """Bit by bit, also where one input is ten thousand times as loud as the rest, as in models with a few massive activations; and it can still be factored."""
        for n in (2, 7, 32, 96):
            x = torch.randn(500, n)
            x[:, n // 2] *= 1e4
            whole = x.T @ x
            whole = whole.tril() + whole.tril(-1).T
            back = unfolded(folded(whole))
            self.assertTrue(torch.equal(back, whole), n)
            self.assertEqual(folded(whole).numel(), (n + n % 2 + 1) * ((n + 1) // 2))
        halves(back, 16, 0.01)

    def test_rows_that_do_not_feel_each_other_are_priced_alike_in_slices(self) -> None:
        weight, into, mass = torch.randn(64, 32), square(32, 4), torch.rand(64)
        made = searched(weight)
        whole, sliced = Squares(into, mass.diag(), 2.0), Squares(into, mass, 2.0)
        with mock.patch("fourbit.AT_ONCE", 160):
            self.assertAlmostEqual(whole.nats(weight, made, 9) / sliced.nats(weight, made, 9), 1, places=5)

    def test_a_loud_place_counts_for_what_it_can_cost(self) -> None:
        """999 places with |x|^2 |d|^2 = 1 and one with 1,000. A place of 1 costs c = s / 2 nats by plain rounding. With `most` = 10 c the quiet ones keep 1 / (1 + 1/10) = 10/11 each,
        the loud one 1,000 / (1 + 100) = 1,000/101; so its share falls from 1,000 / 1,999 to (1,000/101) / (999 x 10/11 + 1,000/101)."""
        x, d = torch.zeros(1000, 32), torch.zeros(1000, 16)
        x[:-1, 3], d[:-1, 5], x[-1, 7], d[-1, 9] = 2.0, 0.5, 10.0, 10**0.5
        weight = torch.randn(16, 32)
        s = float((weight - searched(weight, plain=True).dense()).square().mean())
        here = torch.device("cpu")
        limited, free, old = (Squares.blank(16, 32, here, limit_of(weight, most)) for most in (10 * s / 2, 0.0, 0.0))
        for part in (slice(0, 400), slice(400, 1000)):
            limited.add(x[part], d[part])
            free.add(x[part], d[part])
        loud, quiet = 1000 / 101, 999 * 10 / 11
        self.assertAlmostEqual(limited.mass / (loud + quiet), 1, places=5)
        for one, at, share in ((limited.into, (3, 7), quiet / (quiet + loud)), (limited.out, (5, 9), quiet / (quiet + loud)), (free.into, (3, 7), 999 / 1999), (free.out, (5, 9), 999 / 1999)):
            self.assertAlmostEqual(float(one[at[0], at[0]] / one.trace()), share, places=5)
            self.assertAlmostEqual(float(one[at[1], at[1]] / one.trace()), 1 - share, places=5)
        self.assertAlmostEqual(limited.loud()["place"], 1000 / 1999, places=6)
        self.assertAlmostEqual(limited.loud()["hundredth"], 1009 / 1999, places=6)
        self.assertAlmostEqual(limited.loud()["taken"], 1 - (loud + quiet) / 1999, places=5)
        for part in (slice(0, 400), slice(400, 1000)):  # as it was before there was a limit, to the last bit
            some_x, some_d = x[part], d[part]
            old.into += (some_x * some_d.square().sum(-1, keepdim=True).sqrt()).T @ (some_x * some_d.square().sum(-1, keepdim=True).sqrt())
            old.out += (some_d * some_x.square().sum(-1, keepdim=True).sqrt()).T @ (some_d * some_x.square().sum(-1, keepdim=True).sqrt())
        self.assertTrue(torch.equal(free.into, old.into) and torch.equal(free.out, old.out))
        self.assertEqual(free.loud()["taken"], 0.0)

    def test_squares_of_two_sets_add_up_to_those_of_all_their_texts(self) -> None:
        """Twelve texts at once, or in two parts, every text with the same dice: the sum of the parts must be what the twelve left, experts and their average, head and table of words.
        A quant within a budget, chosen and made by the sum, costs what one made by the whole costs, and the gauge says the same. The parts themselves stay as they were."""
        real = torch.Generator
        dice = lambda device: mock.Mock(manual_seed=lambda seed: real(device).manual_seed(7))
        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            by, every, other = ("--model", model_in(at, "mixtral")), words(12, 40, 3), words(4, 40, 5)
            with mock.patch.object(torch, "Generator", dice):
                for name, some in (("all", every), ("one", every[:5]), ("two", every[5:]), ("other", other)):
                    self.assertEqual(tool("prices", *by, "--texts", texts_in(at / f"{name}.safetensors", some), "--out", at / name, "--rows", 1)[0], 0)
            parts = at / "one", at / "two"
            before = {path: path.read_bytes() for part in parts for path in part.iterdir()}
            for path in (at / "all").glob("*.safetensors"):
                held, sums = load_file(path), held_by(list(parts), path.name)
                self.assertEqual(held.keys(), sums.keys())
                for key, value in held.items():
                    np.testing.assert_allclose(sums[key], value, rtol=1e-4, atol=1e-4 * float(value.nan_to_num().abs().max()), err_msg=key)
            whole, summed = told_by([at / "all"]), told_by(list(parts))
            of = lambda told: {(one["layer"], one["matrix"]): one["reads"] for one in told["matrices"]}
            self.assertEqual((summed["places"], of(summed)), (12 * 40, of(whole)))
            made = {}
            for name, squares in (("whole", [at / "all"]), ("summed", parts)):
                self.assertEqual(tool("make", *by, "--squares", *squares, "--out", at / name, "--forms", "nvfp4,int8", "--budget", "+10%")[0], 0)
                self.assertEqual(tool("gauge", *by, "--squares", *squares, "--other", at / "other", "--out", at / f"{name}.json", "both")[0], 0)
                made[name] = json.loads((at / name / "made.json").read_text()), json.loads((at / f"{name}.json").read_text())["nats"]
            self.assertAlmostEqual(made["summed"][0]["foretold"] / made["whole"][0]["foretold"], 1, places=2)
            for way, nats in made["whole"][1].items():
                np.testing.assert_allclose(made["summed"][1][way], nats, rtol=0.01)
            self.assertEqual({path: path.read_bytes() for path in before}, before)
            # Without room for both: the second part is laid onto the first, which must give the same sum to the last bit, once, and also after a run that was broken off.
            for name in ("onto", "cut"):
                shutil.copytree(at / "one", at / name)
            lay = lambda name: tool("prices", *by, "--texts", at / "two.safetensors", "--rows", 1, "--out", at / name, "--onto")
            with mock.patch.object(torch, "Generator", dice):
                self.assertEqual(lay("onto")[0], 0)
                with self.assertRaisesRegex(ValueError, "7 of the 7 texts of .*two.safetensors are in .* already"):
                    lay("onto")
                shutil.copy(at / "onto" / "layer-001.safetensors", at / "cut" / "layer-001.safetensors")
                with self.assertRaisesRegex(ValueError, "layer-001.safetensors and prices.json do not hold the same texts: .* with two .* was broken off"):
                    tool("make", *by, "--squares", at / "cut", "--out", at / "never")
                with self.assertRaisesRegex(ValueError, "with two .* was broken off"):  # nor may a third set hide that
                    tool("prices", *by, "--texts", at / "other.safetensors", "--out", at / "cut", "--onto")
                with mock.patch.object(Path, "write_text", broken_off), self.assertRaisesRegex(OSError, "no space left"):  # all files done, and then the disk is full
                    lay("cut")
                self.assertEqual(json.loads((at / "cut" / "prices.json").read_text()), json.loads((at / "one" / "prices.json").read_text()))
                self.assertEqual(lay("cut")[0], 0)
            for name in ("onto", "cut"):
                self.assertEqual({path.name for path in (at / name).iterdir()}, {path.name for path in (at / "one").iterdir()})  # no half file is left
                self.assertEqual({key: told_by([at / name])[key] for key in ("places", "sets", "collections", "matrices")}, {key: summed[key] for key in ("places", "sets", "collections", "matrices")})
                for path in (at / name).glob("*.safetensors"):
                    held, sums = load_file(path), held_by(list(parts), path.name)
                    self.assertEqual(held.keys(), sums.keys())
                    for key, value in held.items():
                        np.testing.assert_array_equal(value, sums[key], err_msg=f"{path} {key}")
            with self.assertRaisesRegex(ValueError, "7 of the 7 texts of .*two.safetensors are in .* already"):
                tool("make", *by, "--squares", at / "onto", at / "two", "--out", at / "never")

    def test_squares_add_up_only_of_the_same_weights_taken_alike_and_of_new_texts(self) -> None:
        """Onto the squares of five texts: the same five under another name, twelve that hold them, another limit, another share of the average, a model trained further. Each is told
        before a file is touched, side by side as well."""
        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            model, every = model_in(at, "mixtral"), words(12, 40, 3)
            for name, some in (("five", every[:5]), ("renamed", every[:5]), ("twelve", every), ("seven", every[5:])):
                texts_in(at / f"{name}.safetensors", some)
            further = shutil.copytree(model, at / "further")
            held = load_file(further / "model.safetensors")
            held["model.layers.1.self_attn.v_proj.weight"] += 1e-3
            save_file(held, further / "model.safetensors", metadata={"format": "pt"})
            take = lambda of, texts, out, *more: tool("prices", "--model", of, "--texts", at / f"{texts}.safetensors", "--out", at / out, *more)
            take(model, "five", "squares")
            before = {path: path.read_bytes() for path in (at / "squares").iterdir()}
            for number, (of, texts, more, said) in enumerate(((model, "renamed", (), "5 of the 5 texts"), (model, "twelve", (), "5 of the 12 texts"), (further, "seven", (), "are of other weights"),
                                                              (model, "seven", ("--most", 1e-4), "with --most 0, .* with 0.0001: take them alike"),
                                                              (model, "seven", ("--borrow", 8), "with --borrow 256, .* with 8: take them alike"))):
                with self.subTest(said):
                    with self.assertRaisesRegex(ValueError, said):
                        take(of, texts, "squares", "--onto", *more)
                    take(of, texts, f"beside-{number}", *more)
                    with self.assertRaisesRegex(ValueError, said):
                        tool("make", "--model", model, "--squares", at / "squares", at / f"beside-{number}", "--out", at / "never")
            self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_the_table_of_words_hears_the_limit_too(self) -> None:
        """Its square is the sum of what came back to each place of the texts, every place weighed by 1 / (1 + |d|^2 s / (2 most)), where s is what plain rounding leaves of a weight,
        squared, in the mean: the square is made here once more from what the walk sends back."""
        real, sent = Walk.words, []

        def words_(walk: Walk, tokens: torch.Tensor, back: torch.Tensor) -> torch.Tensor:
            sent.append(real(walk, tokens, back).double().flatten(0, 1))
            return sent[-1].float().reshape(*tokens.shape, -1)

        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            model, texts = model_in(at, "qwen3"), texts_in(at / "fit.safetensors", words(6, 40, 3))
            for most in (0.0, 1e-4):
                sent.clear()
                with mock.patch.object(Walk, "words", words_):
                    self.assertEqual(tool("prices", "--model", model, "--texts", texts, "--out", at / f"at-{most}", "--most", most)[0], 0)
                d, table = torch.cat(sent), Checkpoint(model).tensor("model.embed_tokens.weight").float()
                left = float((table - searched(table, plain=True).dense()).square().mean())
                size = d.square().sum(-1)
                weight = 1 / (1 + size * left / (2 * most)) if most else torch.ones(len(d), dtype=torch.double)
                self.assertTrue(float(weight.min()) < 0.5 or not most)
                held = Squares.unpacked(load_file(at / f"at-{most}" / "outside.safetensors"), "table", "cpu")
                np.testing.assert_allclose(held.into, d.T @ (d * weight[:, None]), rtol=1e-3, atol=1e-6 * float(size.sum()))
                self.assertEqual((held.mass, held.reads, float(held.out.sum())), (6 * 40, 6 * 40, 6 * 40))
                told = next(one for one in json.loads((at / f"at-{most}" / "prices.json").read_text())["matrices"] if one["matrix"] == "table")
                self.assertAlmostEqual(told["loud"]["place"], float(size.max() / size.sum()), places=5)
                self.assertAlmostEqual(told["loud"]["taken"], 1 - float((weight * size).sum() / size.sum()), places=5)

    def test_the_loudest_matrices_are_shown(self) -> None:
        """Twelve layers, layer n with n / 100 in a thousandth of its places: ten lines, 11 to 2; and of two experts the louder."""
        loud = lambda share: {"place": 0.01, "thousandth": share, "hundredth": 0.5, "taken": 0.0}
        matrices = [{"layer": n, "matrix": f"bank[{e}]", "loud": loud(n / 100 / (e + 1))} for n in range(12) for e in (0, 1)] + [{"layer": None, "matrix": "table", "loud": {}}]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            show_loud(matrices, 0.1)
        lines = said.getvalue().splitlines()
        self.assertEqual([(int(line.split()[0]), float(line.split()[3])) for line in lines[1:-1]], [(n, n / 100) for n in range(11, 1, -1)])
        self.assertIn("prices.json", lines[-1])

    def test_a_rare_expert_borrows(self) -> None:
        x, d = torch.randn(50, 32), torch.randn(50, 16)
        busy, idle = Squares.blank(16, 32, torch.device("cpu")), Squares.blank(16, 32, torch.device("cpu"))
        busy.add(x, d)
        both = average([busy, idle])
        weight = torch.randn(16, 32)
        made = searched(weight)
        self.assertEqual((idle.nats(weight, made, 50), both.reads), (0.0, 50))
        lent = idle.with_average(both, 5)
        self.assertAlmostEqual(lent.nats(weight, made, 50) / busy.nats(weight, made, 50), 0.1, places=5)  # five reads instead of fifty


class InAFolder(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.at = Path(self.folder.name)

    def do(self, *words_: object) -> str:
        status, said = tool(*words_)
        self.assertEqual(status, 0, said)
        return said


class Whole(InAFolder):
    """The way from a model to a checkpoint, as a person goes it."""

    def test_from_model_to_checkpoint(self) -> None:
        for kind in ("qwen3", "mixtral"):
            model, at = model_in(self.at, kind), self.at / f"{kind}-out"
            fit = texts_in(self.at / "fit.safetensors", words(24, 40, 3))
            test = texts_in(self.at / "test.safetensors", words(24, 40, 4), ["prose", "code"] * 12)
            self.do("prices", "--model", model, "--texts", fit, "--out", at / "squares", "--rows", 8)
            foretold = {}
            for rule in ("plain", "searched", "one", "both", "spoiled"):
                self.do("make", "--model", model, "--squares", at / "squares", "--rule", rule, "--out", at / rule)
                foretold[rule] = json.loads((at / rule / "made.json").read_text())["foretold"]
            self.assertEqual(sorted(foretold, key=lambda rule: -foretold[rule]), ["spoiled", "plain", "searched", "one", "both"])
            judge = ("--model", model, "--texts", test, "--out", at / "judge", "--rows", 8)
            self.do("judge", "original", *judge)
            said = self.do("judge", "trial", *judge, "--quant", at / "plain", at / "spoiled")
            self.assertIn("original again: KL at most 0 at any place", said)
            self.assertIn("The judge SEES", said)
            rule = self.at / "rule.json"
            limits = {"min_texts_per_kind": 5, "min_agreement": 0.0, "max_clear_miss": 1.0, "max_kl": 1e-6, "max_extra_kl": 1e-6}
            rule.write_text(json.dumps(limits))
            status, said = tool("judge", "quant", *judge, "--name", "spoiled-by-rule", "--quant", at / "spoiled", "--rule", rule)
            self.assertEqual((status, "FAIL" in said), (1, True))
            self.do("judge", "quant", *judge, "--name", "both", "--quant", at / "both")
            *said, enough = self.do("judge", "compare", *judge, "--pair", "plain", "both").splitlines()
            self.assertIn("These 24 texts tell two such quants apart", enough)
            self.assertEqual([(line.split()[0], line.split()[-1]) for line in said], [(kind_, "closer") for kind_ in ("prose", "code", "all")])

            self.do("checkpoint", "--model", model, "--made", at / "both", "--out", at / "public")
            # Judged as a whole checkpoint it is the same quant, and Transformers' own model with these weights has the same scores.
            self.do("judge", "quant", *judge, "--name", "public", "--quant", at / "public")
            one, other = (np.load(at / "judge" / "test" / f"{name}.npz")["kl"] for name in ("both", "public"))
            self.assertTrue(np.array_equal(one, other))
            public, original = Checkpoint(at / "public"), Checkpoint(model)
            for name in public.names:
                stem = name.removesuffix(".weight")
                if f"{stem}.weight_scale_2" not in public.places:
                    self.assertTrue(torch.equal(public.raw(name), original.raw(name)), name)
                    continue
                rows, columns = original.form(name)[1]
                forms = {end: public.form(stem + end) for end in (".weight", ".weight_scale", ".weight_scale_2")}
                self.assertEqual(forms, {".weight": ("U8", [rows, columns // 2]), ".weight_scale": ("F8_E4M3", [rows, columns // 16]), ".weight_scale_2": ("F32", [])}, name)
            scale = lambda name: float(public.raw(f"model.layers.0.{name}.weight_scale_2"))
            self.assertEqual(len({scale(f"self_attn.{x}_proj") for x in "qkv"}), 1)
            up = ("mlp.gate_proj", "mlp.up_proj") if kind == "qwen3" else ("block_sparse_moe.experts.2.w1", "block_sparse_moe.experts.2.w3")
            self.assertEqual(scale(up[0]), scale(up[1]))
            told = json.loads((at / "public" / "config.json").read_text())["quantization_config"]
            self.assertEqual((told["quant_method"], told["quant_algo"], told["group_size"]), ("modelopt", "W4A16_NVFP4", 16))
            self.assertEqual("lm_head" in told["ignore"], True)

    def test_a_head_of_its_own_in_the_form_of_llm_compressor(self) -> None:
        """A model whose head is its table of words cannot have the head rounded; its untied copy can. The copy is the same model, and so is a tied quant held against it. Written as
        compressed-tensors the head and the dearest matrices are INT8 with a scale a row, all others NVFP4; read again they are what was judged."""
        tied, model = model_in(self.at, "llama"), self.at / "untied"
        fit, test = texts_in(self.at / "fit.safetensors", words(12, 32, 3)), texts_in(self.at / "test.safetensors", words(8, 32, 4))
        self.do("prices", "--model", tied, "--texts", fit, "--out", self.at / "tied-squares")
        with self.assertRaisesRegex(ValueError, "`untie` gives it one of its own"):
            tool("make", "--model", tied, "--squares", self.at / "tied-squares", "--head", "int8", "--out", self.at / "none")
        self.do("untie", "--model", tied, "--out", model)
        judge = ("--model", model, "--texts", test, "--out", self.at / "judge")
        self.do("judge", "original", *judge)
        self.assertIn("all          KL 0.00000", self.do("judge", "quant", *judge, "--name", "tied", "--quant", tied))
        self.do("prices", "--model", model, "--texts", fit, "--out", self.at / "squares")
        make = ("make", "--model", model, "--squares", self.at / "squares", "--rule", "searched")
        self.do(*make, "--head", "int8", "--forms", "nvfp4,int8", "--budget", "+15%", "--out", self.at / "made")
        self.do(*make, "--out", self.at / "kept")
        made, kept = (json.loads((self.at / name / "made.json").read_text()) for name in ("made", "kept"))
        forms = {name: one["form"] for name, one in made["matrices"].items()}
        self.assertEqual((forms["lm_head.weight"], set(forms.values()), "lm_head.weight" in kept["matrices"]), ("int8", {"nvfp4", "int8"}, False))
        # Read for each word, by hand: head and layers whole, the table not at all. The model's files are in FP32; norms are 64 numbers each, five of them.
        shapes = {name: Checkpoint(model).form(name)[1] for name in forms}
        by_hand = 5 * 64 * 4 + sum(NVFP4.size(*shape) if forms[name] == "nvfp4" else shape[0] * shape[1] + 2 * shape[0] for name, shape in shapes.items())
        self.assertEqual(made["read"], by_hand)
        of_layers = {form: sum(rows * columns for name, (rows, columns) in shapes.items() if name != "lm_head.weight" and forms[name] == form) for form in ("nvfp4", "int8")}
        self.assertEqual((made["shares"], kept["shares"]), ({form: count / sum(of_layers.values()) for form, count in of_layers.items()}, {"nvfp4": 1.0}))  # the head is no part of them
        self.assertEqual(kept["read"], 5 * 64 * 4 + 96 * 64 * 4 + sum(NVFP4.size(*shape) for name, shape in shapes.items() if name != "lm_head.weight"))
        with self.assertRaisesRegex(ValueError, "form of modelopt"):
            tool("checkpoint", "--model", model, "--made", self.at / "made", "--out", self.at / "none")
        self.do("checkpoint", "--model", model, "--made", self.at / "made", "--as", "compressed-tensors", "--out", self.at / "public")
        public, config = Checkpoint(self.at / "public"), json.loads((self.at / "public" / "config.json").read_text())
        for name, (rows, columns) in shapes.items():
            want = {"_packed": ("U8", [rows, columns // 2]), "_scale": ("F8_E4M3", [rows, columns // 16]), "_global_scale": ("F32", [1])} if forms[name] == "nvfp4" else {
                "_packed": ("I32", [rows, columns // 4]), "_scale": ("BF16", [rows, 1]), "_shape": ("I64", [2])}
            self.assertEqual({end: public.form(name + end) for end in want}, want, name)
            self.assertNotIn(name, public.places)
        groups = config["quantization_config"]["config_groups"]
        self.assertFalse(config["tie_word_embeddings"])
        self.assertEqual({(target + ".weight", group["weights"]["num_bits"]) for group in groups.values() for target in group["targets"]}, {(name, 4 if form == "nvfp4" else 8) for name, form in forms.items()})
        self.assertEqual(config["quantization_config"]["ignore"], [])
        for name in ("made", "public"):
            self.do("judge", "quant", *judge, "--name", name, "--quant", self.at / name)
        one, other = (np.load(self.at / "judge" / "test" / f"{name}.npz")["kl"] for name in ("made", "public"))
        self.assertTrue(np.allclose(one, other, rtol=1e-3, atol=1e-7))
        self.assertGreater(one.mean(), 1e-5)

    def test_an_expert_is_read_as_often_as_it_is_asked(self) -> None:
        """Each word asks two of four experts of the same size: half of their bytes. Everything else is read whole, but for the table of words."""
        model = model_in(self.at, "mixtral")
        self.do("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(8, 32)), "--out", self.at / "squares")
        self.do("make", "--model", model, "--squares", self.at / "squares", "--rule", "plain", "--out", self.at / "made")
        source, by_hand = Checkpoint(model), 0.0
        for name in source.names:
            shape = source.form(name)[1]
            whole = 4 * float(np.prod(shape)) if len(shape) == 1 or "gate." in name or "lm_head" in name else NVFP4.size(*shape)
            by_hand += 0 if "embed" in name else whole / 2 if "experts" in name else whole
        self.assertAlmostEqual(json.loads((self.at / "made" / "made.json").read_text())["read"] / by_hand, 1, places=6)

    def test_a_tied_head_is_left_out_only_when_it_is_the_table(self) -> None:
        table, tied = torch.randn(9, 4), {"tie_word_embeddings": True}
        for name, head, config, left in (("copy", table, tied, {"lm_head.weight"}), ("other", table + 1, tied, set()), ("untied", table, {}, set())):
            (self.at / name).mkdir()
            save_file({"model.embed_tokens.weight": table.clone(), "lm_head.weight": head.clone()}, self.at / name / "model.safetensors")
            self.assertEqual(tied_heads(Checkpoint(self.at / name), config), left, name)

    def test_a_budget_buys_what_hurts_most(self) -> None:
        model = model_in(self.at, "qwen3")
        self.do("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(24)), "--out", self.at / "squares", "--rows", 8)
        source = Checkpoint(model)
        told = json.loads((self.at / "squares" / "prices.json").read_text())
        whole = sum(p.numel() * 4 for p in (source.raw(name) for name in source.names))
        keep = __import__("re").compile("lm_head|embed")
        all_kept = choose(source, told, keep, ["nvfp4", "fp8"], whole)
        self.assertEqual(set(all_kept.values()), {"kept"})
        some = choose(source, told, keep, ["nvfp4", "fp8"], whole // 2)
        self.do("make", "--model", model, "--squares", self.at / "squares", "--rule", "searched", "--forms", "nvfp4,fp8", "--budget", whole * 2 // 5, "--out", self.at / "mixed")
        size = sum(p.stat().st_size for p in (self.at / "mixed").glob("*.safetensors"))
        self.assertLess(size, whole * 2 // 5)
        self.assertEqual(len({joined(f"model.layers.0.self_attn.{x}_proj.weight") for x in "qkv"}), 1)
        # Every other way to choose that fits costs at least as much: here by trying them all on one layer's four lots.
        lots: dict[str, list[dict[str, Any]]] = {}
        for one in told["matrices"]:
            if one["layer"] is not None:
                lots.setdefault(joined(one["parts"][0][0]), []).append(one)
        price = {(lot, form): sum(one["nats"].get(form, 0.0) for one in ones) for lot, ones in lots.items() for form in ("nvfp4", "fp8", "kept")}
        bytes_ = {(lot, form): sum({"nvfp4": NVFP4.size(one["rows"], one["columns"]), "fp8": one["rows"] * one["columns"] + 4, "kept": 4 * one["rows"] * one["columns"]}[form] for one in ones)
                  for lot, ones in lots.items() for form in ("nvfp4", "fp8", "kept")}
        rest = whole - sum(bytes_[lot, "kept"] for lot in lots)
        best = min(sum(price[lot, form] for lot, form in zip(lots, way)) for way in __import__("itertools").product(("nvfp4", "fp8", "kept"), repeat=len(lots))
                   if rest + sum(bytes_[lot, form] for lot, form in zip(lots, way)) <= whole // 2)
        self.assertAlmostEqual(sum(price[item] for item in some.items()) / best, 1, places=4)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            choose(source, told, keep, ["nvfp4"], 100)
        # In percent above all in the first form, whose bytes are counted here by hand: nothing more buys nothing, 40 % more buys what as many bytes buy.
        smallest = rest + sum(bytes_[lot, "nvfp4"] for lot in lots)
        self.assertEqual(set(choose(source, told, keep, ["nvfp4", "fp8"], budget("+0%")).values()), {"nvfp4"})
        self.assertEqual(choose(source, told, keep, ["nvfp4", "fp8"], budget("+40%")), choose(source, told, keep, ["nvfp4", "fp8"], budget(str(round(1.4 * smallest)))))

    def test_a_broken_run_goes_on_and_another_does_not_mix_in(self) -> None:
        model = model_in(self.at, "qwen3")
        self.do("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(24)), "--out", self.at / "squares", "--rows", 8)
        order = ("make", "--model", model, "--squares", self.at / "squares", "--out", self.at / "made", "--rule")
        self.do(*order, "one")
        first = (self.at / "made" / "layer-001.safetensors").read_bytes()
        for name in ("layer-001.json", "layer-001.safetensors", "made.json"):
            (self.at / "made" / name).unlink()
        self.assertNotIn("layer-000", self.do(*order, "one"))
        self.assertEqual((self.at / "made" / "layer-001.safetensors").read_bytes(), first)
        with self.assertRaisesRegex(ValueError, "other options"):
            tool(*order, "both")

    def test_several_processes_do_what_one_does(self) -> None:
        """Three processes with a third of the texts each find the squares that one finds with all, experts included that one share never saw; two make the same files, byte by byte.
        The draw of a word hangs on its text alone, so the sums can only differ by the order of adding."""
        for kind in ("llama", "mixtral"):
            model, texts = model_in(self.at, kind), texts_in(self.at / "fit.safetensors", words(7, 24))
            for name, device in (("one", "cpu"), ("three", "cpu,cpu,cpu")):
                self.do("prices", "--model", model, "--texts", texts, "--out", self.at / kind / name, "--device", device, "--rows", 2)
            one, three = (json.loads((self.at / kind / name / "prices.json").read_text()) for name in ("one", "three"))
            self.assertEqual([(m["matrix"], m["reads"]) for m in one["matrices"]], [(m["matrix"], m["reads"]) for m in three["matrices"]])
            for path in sorted((self.at / kind / "one").glob("*.safetensors")):
                a, b = load_file(path), load_file(self.at / kind / "three" / path.name)
                self.assertEqual(a.keys(), b.keys())
                for key, value in a.items():
                    self.assertTrue(torch.allclose(value, b[key], rtol=1e-4, atol=1e-5 * float(value.nan_to_num().abs().max())), (path.name, key))
            for name, device in (("alone", "cpu"), ("two", "cpu,cpu")):
                self.do("make", "--model", model, "--squares", self.at / kind / "one", "--rule", "searched", "--out", self.at / kind / name, "--device", device)
            alone, two = (sorted((self.at / kind / name).iterdir()) for name in ("alone", "two"))
            self.assertEqual([path.name for path in alone], [path.name for path in two])
            self.assertTrue(all(a.read_bytes() == b.read_bytes() for a, b in zip(alone, two)))

    def test_a_process_that_fails_is_seen_beside_one_that_waits(self) -> None:
        """The second of two devices does not exist. The first waits for the second to add up with, and would wait for half an hour."""
        model = model_in(self.at, "qwen3")
        order = ("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(4)), "--out", self.at / "squares", "--device", "cpu,cuda:99")
        ended = subprocess.run([sys.executable, "-W", "ignore", requant.__file__, *map(str, order)], capture_output=True, text=True, timeout=120)
        self.assertEqual(ended.returncode, 1)
        self.assertIn("the share on cuda:99 failed with 1", ended.stderr)

    @unittest.skipUnless(sys.platform == "linux", "reads /proc")
    def test_a_share_ended_by_a_signal_is_named_with_it(self) -> None:
        """The second of two is aborted as it starts. The first, ended because of that, is not the one to be named, and memory is not blamed."""
        model = model_in(self.at, "qwen3")
        order = ("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(4)), "--out", self.at / "squares", "--device", "cpu,cpu:0")
        begun = subprocess.Popen([sys.executable, "-W", "ignore", requant.__file__, *map(str, order)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(begun.kill)
        children = Path(f"/proc/{begun.pid}/task/{begun.pid}/children")
        while len(shares := children.read_text().split()) < 2:
            self.assertIsNone(begun.poll())
            time.sleep(0.05)
        os.kill(int(shares[1]), signal.SIGABRT)
        said = begun.communicate(timeout=120)[1]
        self.assertEqual(begun.returncode, 1)
        self.assertIn("the share on cpu:0 was ended by SIGABRT", said)
        self.assertNotIn("memory", said)

    def test_a_fault_in_one_process_ends_them_all(self) -> None:
        """Layer 1's squares are lost, and only the second of two processes needs them."""
        model = model_in(self.at, "qwen3")
        self.do("prices", "--model", model, "--texts", texts_in(self.at / "fit.safetensors", words(4)), "--out", self.at / "squares")
        (self.at / "squares" / "layer-001.safetensors").unlink()
        status, _ = tool("make", "--model", model, "--squares", self.at / "squares", "--out", self.at / "made", "--device", "cpu,cpu")
        self.assertIn("the share on cpu failed with 1", str(status))
        self.assertFalse((self.at / "made" / "made.json").exists())

    def test_a_program_beside_you_is_found(self) -> None:
        """A bare file name means the file in the folder you stand in, not a library of the system. The file here is no library, and that is what the loader says of it."""
        here = os.getcwd()
        os.chdir(self.at)
        self.addCleanup(os.chdir, here)
        Path("rounding.so").write_text("no program")
        with self.assertRaisesRegex(OSError, "invalid ELF header|file too short"):
            OnCard(Path("rounding.so"))

    def test_texts_learnt_from_are_judged_in_the_same_walk(self) -> None:
        """Of 24 texts in three blocks, 10, 7 and 7 of a kind, 16 are taken, every kind in turn. Both sets must come out as if each had been judged alone, and what is known by
        heart is the quotient of four means."""
        model, turn = model_in(self.at, "qwen3"), [0, 10, 17, 1, 11, 18, 2, 12, 19, 3, 13, 20, 4, 14, 21, 5]
        test = texts_in(self.at / "test.safetensors", words(12, 40, 4))
        fit = texts_in(self.at / "fit.safetensors", words(24, 24, 3), ["law"] * 10 + ["prose"] * 7 + ["code"] * 7)
        some = texts_in(self.at / "some.safetensors", words(24, 24, 3)[turn])
        self.do("prices", "--model", model, "--texts", fit, "--out", self.at / "squares", "--rows", 8)
        both, alone = (("--model", model, "--rows", 8, "--out", self.at / name) for name in ("both", "alone"))
        self.do("judge", "original", *alone, "--texts", test)
        with self.assertRaisesRegex(ValueError, "without --learnt"):
            tool("judge", "quant", *alone, "--texts", test, "--learnt", fit, "--name", "itself", "--quant", model)
        self.do("judge", "original", *alone, "--texts", some)
        self.do("judge", "original", *both, "--texts", test, "--learnt", fit)
        kl = {}
        for rule in ("plain", "both"):
            self.do("make", "--model", model, "--squares", self.at / "squares", "--out", self.at / rule, "--rule", rule)
            quant = ("--name", rule, "--quant", self.at / rule)
            said = self.do("judge", "quant", *both, "--texts", test, "--learnt", fit, *quant)
            for texts in (test, some):
                self.do("judge", "quant", *alone, "--texts", texts, *quant)
            for where, there in (("test", "test"), ("test/learnt", "some")):
                got, want = (np.load(self.at / at / f"{rule}.npz")["kl"] for at in (f"both/{where}", f"alone/{there}"))
                np.testing.assert_array_equal(got, want)
                kl[rule, there] = want.mean()
            self.assertRegex(said, rf"{rule} +learnt from +KL {kl[rule, 'some']:.5f}")
        heart = kl["both", "test"] / kl["plain", "test"] / (kl["both", "some"] / kl["plain", "some"])
        self.assertGreater(heart, 1.1)
        self.assertIn(f"By heart: {heart:.1f}", self.do("judge", "compare", *both, "--texts", test, "--learnt", fit, "--pair", "plain", "both"))

    def test_a_judge_that_was_never_tried_gives_no_verdict(self) -> None:
        model, test = model_in(self.at, "qwen3"), texts_in(self.at / "test.safetensors", words(4))
        judge = ("--model", model, "--texts", test, "--out", self.at / "judge")
        self.do("judge", "original", *judge)
        rule = Path(__file__).resolve().parents[1] / "templates" / "rule.json"
        status, said = tool("judge", "quant", *judge, "--name", "itself", "--quant", model, "--rule", rule)
        self.assertEqual(status, 3)
        self.assertIn("not been tried", said)


class Gauge(InAFolder):
    def test_it_says_what_other_texts_say(self) -> None:
        """Each way's figure must be that of a quant really made that way, its errors held against the other texts' squares by the formula of the price page: trace(E' out E in) /
        (2 mass places), summed over the matrices. And what it takes must be the least of them."""
        model = model_in(self.at, "qwen3")
        for name, seed in (("fit", 3), ("other", 5)):
            self.do("prices", "--model", model, "--texts", texts_in(self.at / f"{name}.safetensors", words(24, 40, seed)), "--out", self.at / name, "--rows", 8)
        firm = "both,damp=0.05,damp-out=0.1,shrink=0.25"
        ways = {"searched": ("searched",), "one": ("one",), firm: ("both", "--damp", 0.05, "--damp-out", 0.1, "--shrink", 0.25)}
        said = self.do("gauge", "--model", model, "--squares", self.at / "fit", "--other", self.at / "other", "--layers", "0,1", *list(ways)[1:])
        told = json.loads((self.at / "other" / "prices.json").read_text())
        found = {}
        for way, rule in ways.items():
            self.do("make", "--model", model, "--squares", self.at / "fit", "--out", self.at / way, "--rule", *rule)
            made, original = Checkpoint(self.at / way), Checkpoint(model)
            found[way] = 0.0
            for one in told["matrices"]:
                name = one["parts"][0][0]
                if one["layer"] is None:
                    continue
                squares = Squares.unpacked(load_file(self.at / "other" / f"layer-{one['layer']:03}.safetensors"), one["matrix"], "cpu")
                error, into, out = ((original.tensor(name) - made.tensor(name)).double().numpy(), squares.into.double().numpy(), squares.out.double().numpy())
                found[way] += float(np.trace(error.T @ out @ error @ into)) / (2 * squares.mass * told["places"])
        rows = {line.rsplit(None, 4)[0]: float(line.split()[-3]) for line in said.splitlines() if line.startswith("--rule")}
        for way, options in (("searched", "--rule searched"), ("one", "--rule one --damp 0.1"), (firm, "--rule both --damp 0.05 --damp-out 0.1 --shrink 0.25")):
            self.assertAlmostEqual(rows[options] / found[way], 1, places=2, msg=way)
        best = min(rows, key=lambda options: rows[options])
        self.assertIn(f"Take: make {best}. Foretold against searched scales: {100 * (found[{'--rule one --damp 0.1': 'one', '--rule searched': 'searched'}.get(best, list(ways)[2])] / found['searched'] - 1):+.1f} %", said)

    def test_the_usual_way_stays_unless_another_is_clearly_before_it(self) -> None:
        usual, one, light = gauge.Way("both"), gauge.Way("one"), gauge.Way("both", 0.05, 0.1)
        for nats, take in (({one: 1.2, usual: 1.04, light: 1.0}, usual), ({one: 1.2, usual: 1.06, light: 1.0}, light), ({one: 1.0, light: 1.01}, one)):
            self.assertEqual(gauge.taken(nats), take)

    def test_four_layers_are_enough_and_two_processes_agree(self) -> None:
        """Of six layers `prices --few` writes 0, 2, 3 and 5, as the full run gives them; the gauge finds the same with them as with all six files, and by two processes as by one."""
        with mock.patch.dict(KINDS, {"qwen3": KINDS["qwen3"] | dict(num_hidden_layers=6)}):
            model = model_in(self.at, "qwen3")
        fit, aside = (texts_in(self.at / f"{name}.safetensors", words(8, 24, seed)) for name, seed in (("fit", 3), ("aside", 5)))
        for name, texts, more in (("squares", fit, ()), ("full", aside, ()), ("few", aside, ("--few",))):
            self.do("prices", "--model", model, "--texts", texts, "--out", self.at / name, "--rows", 8, *more)
        few = sorted(path.name for path in (self.at / "few").glob("layer-*"))
        self.assertEqual(few, [f"layer-00{number}.safetensors" for number in (0, 2, 3, 5)])
        for name in (*few, "outside.safetensors"):
            self.assertEqual((self.at / "few" / name).read_bytes(), (self.at / "full" / name).read_bytes(), name)
        found = []
        for other, device in (("full", "cpu"), ("few", "cpu"), ("few", "cpu,cpu")):
            self.do("gauge", "--model", model, "--squares", self.at / "squares", "--other", self.at / other, "--out", self.at / "gauge.json", "--device", device, "one", "both")
            found.append(json.loads((self.at / "gauge.json").read_text()))
        self.assertEqual(found[0], found[1])
        self.assertEqual((found[2]["take"], found[2]["layers"]), (found[0]["take"], [0, 2, 3, 5]))
        for way, nats in found[0]["nats"].items():
            np.testing.assert_allclose(found[2]["nats"][way], nats, rtol=1e-5)

    def test_texts_of_the_same_collection_are_no_other_texts(self) -> None:
        model = model_in(self.at, "qwen3")
        for name, seed, homes in (("first", 3, ("a book", "a court")), ("second", 4, ("a store",)), ("aside", 5, ("a paper", "a court"))):
            self.do("prices", "--model", model, "--texts", texts_in(self.at / f"{name}.safetensors", words(4, 40, seed), None, *homes), "--out", self.at / name)
        with self.assertRaisesRegex(ValueError, "first and .*aside both have texts from a court:"):
            tool("gauge", "--model", model, "--squares", self.at / "second", self.at / "first", "--other", self.at / "aside")


class Trials(InAFolder):
    def plan(self, **more: Any) -> Path:
        model = model_in(self.at, "qwen3")
        texts_in(self.at / "fit.safetensors", words(24, 40, 3))
        texts_in(self.at / "test.safetensors", words(24, 40, 4), ["prose", "code"] * 12)
        path = self.at / "plan.json"
        path.write_text(json.dumps({"model": model.name, "fit": "fit.safetensors", "test": "test.safetensors", "work": "work", "options": {"all": "--rows 8"}} | more))
        return path

    def test_two_places_share_a_list(self) -> None:
        """One place prices, gauges and makes, the other judges from copies on its own disk; both begin together. A quant whose form nobody knows fails and is not judged, the rest
        goes on. The model itself must come out at 0, and the book's figure is the change of the mean KL as numpy finds it in the judge's files."""
        texts_in(self.at / "aside.safetensors", words(8, 40, 5))
        quants = [{"name": "both", "make": "gauged --borrow 9", "expect": [-99, -1], "why": "it did elsewhere"}, {"name": "worse", "make": "--rule plain", "expect": [5, 9]},
                  {"name": "unknown", "make": "--forms nvfp5"}, {"name": "itself", "folder": "qwen3"}, {"name": "little", "make": "--rule one", "prices": "--first 6"}]
        plan = self.plan(aside="aside.safetensors", quants=quants, places={"cards": {"does": ["prices", "make"]}, "desk": {"does": ["judge"], "copy": "own"}})
        entry = Path(requant.__file__)
        judge_ = subprocess.Popen([sys.executable, "-W", "ignore", entry, "trials", plan, "--at", "desk"], stdout=subprocess.PIPE, text=True)
        status, said = tool("trials", plan, "--at", "cards")
        told = judge_.communicate()[0]
        self.assertEqual((status, judge_.returncode), (1, 0), said + told)
        steps = {path.stem: json.loads(path.read_text()) for path in (self.at / "work" / "steps").glob("*.json")}
        self.assertEqual([one["place"] for name, one in sorted(steps.items()) if name.partition("-")[0] in ("judge", "original", "trial")], ["desk"] * 7)
        self.assertEqual({one["place"] for name, one in steps.items() if name.startswith("make") or name in ("prices", "prices-first-6", "aside", "gauge")}, {"cards"})
        self.assertEqual({name: json.loads((self.at / "work" / name / "prices.json").read_text())["places"] for name in ("squares", "squares-first-6")}, {"squares": 24 * 40, "squares-first-6": 6 * 40})
        self.assertTrue(json.loads((self.at / "work" / "quants" / "little" / "options.json").read_text())["squares"].endswith("squares-first-6"))
        self.assertNotIn("judge-unknown", steps)
        self.assertLess((self.at / "work" / "judged" / "test" / "plain.npz").stat().st_mtime, steps["trial"]["began"])  # judged once: the trial took it from there
        self.assertEqual({name for name, one in steps.items() if one["code"]}, {"make-unknown"})
        self.assertEqual(list((self.at / "own").iterdir()), [])
        book = (self.at / "work" / "BOOK.md").read_text()
        kl = {name: np.load(self.at / "work" / "judged" / "test" / f"{name}.npz")["kl"].mean() for name in ("plain", "both", "worse", "itself")}
        took = json.loads((self.at / "work" / "gauge.json").read_text())["take"]
        self.assertIn(f"| both | gauged: {took} --borrow 9 |", book)
        self.assertIn(f"The gauge: Take: make {took}. Foretold", book)
        self.assertEqual({key: str(json.loads((self.at / "work" / "quants" / "both" / "options.json").read_text())[key]) for key in ("rule", "borrow")}, {"rule": took.split()[1], "borrow": "9.0"})
        self.assertIn(f"Came out {100 * (kl['both'] / kl['plain'] - 1):+.1f} %: as expected", book)
        self.assertIn("| little | --rule one, squares by --first 6 |", book)
        cell = {line.split(" | ")[0][2:]: line.split(" | ")[4] for line in book.splitlines() if line.startswith("| ")}
        old = {name: np.load(self.at / "work" / "judged" / "test" / "learnt" / f"{name}.npz")["kl"].mean() for name in ("plain", "both", "worse", "itself")}
        heart = {name: kl[name] / kl["plain"] / (old[name] / old["plain"]) for name in ("both", "worse")}
        self.assertEqual({name: cell[name] for name in (*old, "little")}, {"plain": f"{old['plain']:.4f}", "itself": f"{old['itself']:.4f}", "little": ""}
                         | {name: f"{old[name]:.4f}, by heart {heart[name]:.1f}" for name in heart})  # what only the first texts were read of is not held against others of them
        self.assertEqual("**It knows its texts by heart" in book, max(heart.values()) >= 2)
        self.assertIn("Came out +0.0 %: CLOSER than expected", book)
        self.assertEqual(kl["itself"], 0)
        self.assertIn("`make unknown` FAILED with 1: ValueError: no such form: nvfp5", book)
        self.assertIn("The judge SEES", book)
        # The plan is put right: only what was open is done.
        before = {path: path.stat().st_mtime_ns for path in (self.at / "work" / "quants").rglob("*.safetensors")}
        plan.write_text(plan.read_text().replace("--forms nvfp5", "--rule searched").replace("[-99, -1]", "[1, 2]"))
        self.assertEqual(tool("trials", plan, "--at", "cards")[0], 0)
        status, said = tool("trials", plan, "--at", "desk")
        self.assertEqual([line.split(" UTC ")[1] for line in said.splitlines() if line.endswith(" begins")], ["judge unknown begins"])
        self.assertTrue(all(path.stat().st_mtime_ns == then for path, then in before.items()))
        self.assertIn("**both**, expected before the run: -99 to -1 %", said)  # as it was written before the run, whatever the plan says now

    def test_a_missing_part_is_told_at_the_start(self) -> None:
        """Only a budget needs SciPy: without this word its lack shows late in a list, after all that came before."""
        with mock.patch.dict(sys.modules, {"scipy": None}):
            self.assertIn("scipy is missing", str(tool("trials", self.plan(quants=[]))[0]))

    def test_a_silent_step_is_asked_and_a_dead_one_told(self) -> None:
        """The program waits for texts that never come: a pipe nobody writes to. It is asked where it stands; then its runner is killed the hard way, and it must not live on."""
        plan = self.plan(quants=[])
        (self.at / "fit.safetensors").unlink()
        os.mkfifo(self.at / "fit.safetensors")
        runner = subprocess.Popen([sys.executable, "-W", "ignore", "-c", f"import sys; sys.path.insert(0, {str(Path(trials.__file__).parent)!r}); import requant, trials; trials.SILENT = 6.0; "
                                   f"sys.argv = ['requant.py', 'trials', {str(plan)!r}]; requant.main()"], stdout=subprocess.PIPE, text=True)
        assert runner.stdout
        lines = [runner.stdout.readline(), runner.stdout.readline()]
        self.assertIn("prices begins", lines[0])
        self.assertIn("no word for", lines[1])
        time.sleep(1)
        log = (self.at / "work" / "steps" / "prices.log").read_text()
        self.assertRegex(log, r'most recent call first[^$]*prices.py", line \d+ in load_texts')
        desk = trials.Desk(self.at / "work")
        state = desk.state("prices")
        self.assertIsInstance(state, trials.Runs)
        self.assertIn("SILENT", state.text)
        child = int(next(path.name for path in Path("/proc").glob("[0-9]*") if (path / "stat").exists() and f") S {runner.pid} " in (path / "stat").read_text()))
        runner.kill()
        runner.communicate()
        self.assertIsInstance(desk.state("prices"), trials.Dead)
        time.sleep(0.5)
        self.assertFalse(Path(f"/proc/{child}").exists())

    def test_a_plan_says_what_is_wrong_with_it(self) -> None:
        for wrong, says in ((dict(quants=[{"name": "a"}]), "one of the two"), (dict(quants=[{"name": "a", "make": "", "against": "b"}]), "b is not in it"), (dict(quants=[], model_="x"), "means nothing"),
                            (dict(quants=[{"name": "a", "make": "gauged"}]), "needs `aside`"),
                            (dict(quants=[{"name": name, "make": "", "prices": how} for name, how in (("a", "--first 6"), ("b", "--first=6"))]), "write them alike"),
                            (dict(quants=[{"name": "a", "make": ""}] * 2), "name of its own")):
            with self.assertRaisesRegex(ValueError, says):
                trials.Plan.read(self.plan(**wrong))


class Rehearsal(InAFolder):
    def test_the_first_layers_of_a_model_with_two_kinds(self) -> None:
        """Six layers, the first dense, five with experts. The cut model must be, for Transformers, the first layers of the whole; and the bytes foretold for the whole must be
        those that the whole then takes."""
        with mock.patch.dict(KINDS, {"deepseek_v3": KINDS["deepseek_v3"] | dict(num_hidden_layers=6)}):
            model = model_in(self.at, "deepseek_v3")
        fit = texts_in(self.at / "fit.safetensors", words(24, 40, 3))
        texts_in(self.at / "test.safetensors", words(24, 40, 4), ["prose", "code"] * 12)
        texts_in(self.at / "aside.safetensors", words(8, 40, 5))
        plan = self.at / "plan.json"
        plan.write_text(json.dumps({"model": model.name, "fit": "fit.safetensors", "test": "test.safetensors", "aside": "aside.safetensors", "work": "work",
                                    "quants": [{"name": "searched", "make": "--rule searched"}, {"name": "ours", "make": "gauged"}]}))
        said = self.do("rehearse", plan, "--out", self.at / "small", "--layers", 2)
        self.assertIn("2 of 6 layers, 2 kinds of them", said)
        self.assertIn("Every step went through", said)
        cut, all_ = (AutoModelForCausalLM.from_pretrained(at, dtype=torch.float32).state_dict() for at in (self.at / "small" / "here" / "model", model))
        self.assertTrue(set(cut) < set(all_) and all(torch.equal(value, all_[name]) for name, value in cut.items()))
        self.assertEqual({name.split(".")[2] for name in cut if ".layers." in name}, {"0", "1"})
        self.assertFalse((self.at / "work").exists())
        priced = self.do("prices", "--model", model, "--texts", fit, "--out", self.at / "squares")
        foretold, found = (float(re.findall(r"learns from (\d+) places", one)[-1]) for one in (said, priced))
        self.assertAlmostEqual(foretold / found, 1, delta=0.3)  # from a few texts and the first of five layers with experts
        cut_ = rehearse.Cut([0, 1, 1, 1, 1, 1], 2)
        sizes = {number: (self.at / "small" / "few" / "squares" / f"layer-{number:03}.safetensors").stat().st_size for number in range(2)}
        real = sum(path.stat().st_size for path in (self.at / "squares").glob("layer-*.safetensors"))
        self.assertAlmostEqual(rehearse.by_kind(sizes, cut_) / real, 1, places=2)

    def test_times_by_hand(self) -> None:
        """A layer of kind 0 takes 1 s and 0.1 s a text, one of kind 1 twice that, and 5 s and 0.2 s a text lie outside. The very first takes 4 s more, once, because everything is
        loaded for it. Ten layers, 3 of kind 0; 100 texts: 5 + 20 + 4 + 3 x 11 + 7 x 22."""
        kinds = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
        def run(texts: int) -> rehearse.Took:
            layers = {("back", 0): 5 + 0.1 * texts, ("back", 1): 1 + 0.1 * texts, ("back", 2): 1 + 0.1 * texts, ("back", 3): 2 + 0.2 * texts}
            return rehearse.Took(texts, 5 + 0.2 * texts + sum(layers.values()), layers, 0, 0)
        self.assertAlmostEqual(rehearse.whole(run(2), run(20), 100, kinds), 5 + 20 + 4 + 3 * 11 + 7 * 22, places=6)

    def test_a_fault_is_told_before_the_long_run(self) -> None:
        plan = Trials.plan(self, quants=[{"name": "unknown", "make": "--forms nvfp5"}])  # type: ignore[arg-type]
        status, said = tool("rehearse", plan, "--out", self.at / "small")
        self.assertEqual(status, 1)
        self.assertIn("STOPPED at make unknown: ValueError: no such form: nvfp5", said)


@unittest.skipUnless(os.environ.get("REQUANT_CARD") and os.environ.get("ROUNDING_SO"), "REQUANT_CARD=cuda:0 beside ROUNDING_SO tries the whole way on a card")
class OnACard(InAFolder):
    def test_a_card_finds_what_a_processor_finds(self) -> None:
        """Prices, the four layers of texts kept aside, gauge, make and judge: by two processes on a card with FP16 factors, and by one on the processor. Each draws the words by its own
        dice, and with 960 places two draws differ by about 3 %: so the two may differ by three times that."""
        card = os.environ["REQUANT_CARD"]
        with mock.patch.dict(KINDS, {"qwen3": KINDS["qwen3"] | dict(num_hidden_layers=6)}):
            model = model_in(self.at, "qwen3")
        fit, aside, test = (texts_in(self.at / f"{name}.safetensors", words(24, 40, seed)) for name, seed in (("fit", 3), ("aside", 5), ("test", 7)))
        gauged, judged, program = [], [], ("--program", os.environ["ROUNDING_SO"])
        for name, devices, device, fast in (("one", "cpu", "cpu", ()), ("card", f"{card},{card}", card, ("--fast",))):
            at = self.at / name
            self.do("prices", "--model", model, "--texts", fit, "--out", at / "squares", "--device", devices, *fast)
            self.do("prices", "--model", model, "--texts", aside, "--few", "--out", at / "aside", "--device", devices, *fast)
            self.do("gauge", "--model", model, "--squares", at / "squares", "--other", at / "aside", "--out", at / "gauge.json", "--device", devices, *(program if fast else ()), "one", "both")
            self.do("make", "--model", model, "--squares", at / "squares", "--out", at / "both", "--device", devices, *(program if fast else ()))
            for more in (("original",), ("quant", "--name", "both", "--quant", at / "both")):
                self.do("judge", more[0], "--model", model, "--texts", test, "--out", at / "judge", "--device", device, *fast, *more[1:])
            gauged.append(json.loads((at / "gauge.json").read_text())["nats"])
            judged.append(float(np.load(at / "judge" / "test" / "both.npz")["kl"].mean()))
        for way, nats in gauged[0].items():
            np.testing.assert_allclose(np.sum(gauged[1][way], 0), np.sum(nats, 0), rtol=0.1, err_msg=way)
        self.assertAlmostEqual(judged[1] / judged[0], 1, delta=0.1)


class HowManyTexts(unittest.TestCase):
    def test_so_many_texts_tell_it_four_times_in_five(self) -> None:
        """Two quants by chance, the second 6 % farther. `enough` reads from one set of 60 texts how many it takes; drawn 200 times, so many texts must tell it in about 80 %."""
        dice = np.random.default_rng(3)

        def pair(n: int) -> tuple[judge.Got, judge.Got, judge.Texts]:
            of_text = dice.gamma(4, 0.02, (n, 1))
            texts = judge.Texts.__new__(judge.Texts)
            texts.kinds, texts.counted = ["prose"] * n, np.ones((n, 1), bool)
            return {"kl": of_text}, {"kl": of_text * (1.06 + 0.2 * dice.standard_normal((n, 1)))}, texts

        guesses = []
        for _ in range(40):
            _, low, high = judge.between(*pair(60), "all", laps=400)
            guesses.append(judge.enough(low, high, 60, 0.06)[1])
        many = int(np.median(guesses))
        told = np.mean([judge.verdict(*judge.between(*pair(many), "all", laps=400)[1:]) == "farther" for _ in range(200)])
        self.assertTrue(0.7 < told < 0.9, (many, told))


class Texts(unittest.TestCase):
    def test_a_source_is_in_one_split(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "documents.jsonl")
            path.write_text("".join(json.dumps({"split": split, "kind": "prose", "source": f"one book#{i}", "text": "x"}) + "\n" for i, split in enumerate(("fit", "test"))))
            with self.assertRaisesRegex(ValueError, "splits"):
                sets.documents(path, "fit", False)

    def test_a_text_may_hold_any_line_mark(self) -> None:
        """Pages of law hold U+2028 and U+0085, which end a line for Python and not for JSON: what is fetched must come back whole."""
        text = "one\u2028two\u0085three\u2029four\nfive " * 400
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sets, "lines", return_value=[{"text": text}] * 3), contextlib.redirect_stdout(io.StringIO()):
            Path(folder, "places.json").write_text(json.dumps([{"split": "fit", "kind": "law", "source": "a", "licence": "", "field": "text", "url": "a"}]))
            tool("texts", "fetch", "--collections", Path(folder, "places.json"), "--each", 2, "--out", Path(folder, "documents.jsonl"))
            self.assertEqual([one["text"] for one in sets.documents(Path(folder, "documents.jsonl"), "fit", False)], [text] * 2)

    def test_three_times_as_many_questions(self) -> None:
        """Two texts of prose, law and code in each split of the template, and six questions for the model to answer; for the gauge always four of a kind and no questions."""
        pool = [{"text": "x" * 9000, "content": "x" * 9000, "instruction": f"What is {i} and {i}, please?", "parent_id": None, "lang": "en"} for i in range(9)]
        asked = [one | {"text": one["instruction"]} for one in pool]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sets, "lines", side_effect=lambda urls, most: asked if "oasst" in urls[0] else pool), contextlib.redirect_stdout(io.StringIO()):
            tool("texts", "fetch", "--each", 2, "--out", Path(folder, "documents.jsonl"))
            got = [json.loads(line) for line in Path(folder, "documents.jsonl").read_text().splitlines()]
        count = lambda split, prompt: sum(one["split"] == split and one["prompt"] == prompt for one in got)
        self.assertEqual([count(split, prompt) for split in ("fit", "test", "aside") for prompt in (False, True)], [6, 6, 6, 6, 12, 0])

    def test_the_collections_of_a_kind_share_its_texts(self) -> None:
        """Eight texts of prose from three collections are 2, 3 and 3; law has one collection and gives all eight; the gauge's three are a number of their own. Of the third only the
        first 15 records are read. For 64 texts twice as many records are read, but not for the gauge's."""
        places = [{"split": split, "kind": kind, "source": name, "licence": "", "field": "text", "url": name} | more
                  for split, kind, name, more in (("fit", "prose", "a", {}), ("fit", "law", "b", {}), ("fit", "prose", "c", {"most": 15}), ("fit", "prose", "d", {}), ("aside", "prose", "e", {"each": 3}))]
        read = {}
        def lines(urls: list[str], most: int) -> list[dict[str, str]]:
            read[urls[0]] = most
            return [{"text": "x" * 9000}] * most
        for each, shares, records in ((8, (2, 8, 3, 3, 3), (50, 50, 15, 50, 50)), (64, (21, 64, 21, 22, 3), (100, 100, 30, 100, 50))):
            with self.subTest(each=each), tempfile.TemporaryDirectory() as folder, mock.patch.object(sets, "lines", side_effect=lines), contextlib.redirect_stdout(io.StringIO()):
                Path(folder, "places.json").write_text(json.dumps(places))
                tool("texts", "fetch", "--collections", Path(folder, "places.json"), "--each", each, "--most", 50, "--out", Path(folder, "documents.jsonl"))
                got = [json.loads(line)["source"][0] for line in Path(folder, "documents.jsonl").read_text().splitlines()]
                self.assertEqual([got.count(name) for name in "abcde"], list(shares))
                self.assertEqual([read[name] for name in "abcde"], list(records))

    def test_a_split_holds_its_own_texts(self) -> None:
        """Of three texts to learn from, one is too short; two others are the gauge's. Each set holds its own, in their order."""
        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            (at / "documents.jsonl").write_text("".join(json.dumps({"split": split, "kind": "law", "source": f"{split}#{i}", "text": f"{split} {i} " + "word " * words}) + "\n"
                                                        for i, (split, words) in enumerate((("fit", 40), ("aside", 40), ("fit", 2), ("fit", 40), ("aside", 40)))))
            of = {}
            with mock.patch.object(sets, "tokenizer_of", return_value=lambda text: mock.Mock(input_ids=[ord(letter) for letter in text])), contextlib.redirect_stdout(io.StringIO()):
                for split in ("fit", "aside"):
                    tool("texts", "rows", "--model", at, "--documents", at / "documents.jsonl", "--split", split, "--length", 32, "--out", at / f"{split}.safetensors")
                    of[split] = json.loads((at / f"{split}.json").read_text())["from"], ["".join(map(chr, row))[:7] for row in load_file(at / f"{split}.safetensors")["tokens"].tolist()]
            self.assertEqual(of, {"fit": (["fit#0", "fit#3"], ["fit 0 w", "fit 3 w"]), "aside": (["aside#1", "aside#4"], ["aside 1", "aside 4"])})

    def test_two_sets_made_apart_share_no_collection(self) -> None:
        """Two people each write a list that is right by itself: one learns from a book, the other judges by a paper, and both asked their questions from one collection. The judge, the
        list of trials and its rehearsal must say so before they begin; so must a set that names no collection. With other questions the judge begins."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sets, "tokenizer_of", return_value=lambda text: mock.Mock(input_ids=[3 + ord(letter) % 90 for letter in text])):
            at = Path(folder)
            model, quiet = model_in(at, "qwen3"), contextlib.redirect_stdout(io.StringIO())
            for split, text, asked in (("fit", "a book", "questions"), ("test", "a paper", "questions"), ("other", "a paper", "more questions")):
                (at / f"{split}.jsonl").write_text(json.dumps({"split": split, "kind": "prose", "source": f"{text}#7", "text": "word " * 20}) + "\n")
                (at / f"said-{split}.jsonl").write_text(json.dumps({"kind": "answers", "source": f"{asked}#1", "given": 9, "words": list(range(3, 43))}) + "\n")
                with quiet:
                    tool("texts", "rows", "--model", model, "--documents", at / f"{split}.jsonl", "--split", split, "--length", 40, "--answers", at / f"said-{split}.jsonl", "--out", at / f"{split}.safetensors")
            plan = at / "plan.json"
            plan.write_text(json.dumps({"model": model.name, "fit": "fit.safetensors", "test": "test.safetensors", "work": "work", "quants": []}))
            judge_ = ("judge", "original", "--model", model, "--learnt", at / "fit.safetensors", "--out", at / "judged", "--texts")
            for order in ((*judge_, at / "test.safetensors"), ("trials", plan), ("rehearse", plan, "--out", at / "small")):
                with self.assertRaisesRegex(ValueError, "both have texts from questions:"):
                    tool(*order)
            self.assertFalse((at / "judged").exists() or list(at.glob("**/steps/*")))
            self.assertEqual(tool(*judge_, at / "other.safetensors")[0], 0)
            (at / "other.json").write_text((at / "other.json").read_text().replace("collections", "places"))
            with self.assertRaisesRegex(ValueError, "other.json does not say from which collections"):
                tool(*judge_, at / "other.safetensors")

    def test_answers_of_a_server(self) -> None:
        """A server that repeats the last word it was given as often as asked for: once as words, once only as text. Prompt and answer must come back in the prompts' order, with the
        maker's temperature asked for; and what a server refuses is told in its own words."""
        heard: list[dict[str, Any]] = []

        class Server(http.server.BaseHTTPRequestHandler):
            def reply(self, status: int, body: dict[str, Any]) -> None:
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self) -> None:
                self.reply(200, {"data": [{"id": "it"}]})

            def do_POST(self) -> None:
                ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                heard.append(ask)
                if ask["max_tokens"] > 3:
                    return self.reply(400, {"error": "too long for me"})
                last = [ask["prompt"][-1]] * ask["max_tokens"]
                self.reply(200, {"choices": [{"text": "".join(map(chr, last))} | ({"token_ids": last} if last[0] == ord("a") else {})]})

            def log_message(self, *_: Any) -> None:
                pass

        class ByLetter:
            def apply_chat_template(self, said: list[dict[str, str]], **_: Any) -> list[int]:
                return [1, *map(ord, said[0]["content"])]

            def __call__(self, text: str, **_: Any) -> Any:
                return mock.Mock(input_ids=[ord(letter) for letter in text])

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sets, "tokenizer_of", return_value=ByLetter()):
            at = Path(folder)
            (at / "generation_config.json").write_text('{"temperature": 0.6, "eos_token_id": 2}')
            (at / "documents.jsonl").write_text("".join(json.dumps({"split": "fit", "kind": "answers", "source": f"q#{i}", "text": text, "prompt": True}) + "\n" for i, text in enumerate(("za", "yb"))))
            order = ("texts", "answers", "--model", at, "--documents", at / "documents.jsonl", "--split", "fit", "--out", at / "said.jsonl", "--server", f"http://127.0.0.1:{server.server_port}/")
            tool(*order, "--length", 3)
            said = [json.loads(line) for line in (at / "said.jsonl").read_text().splitlines()]
            self.assertEqual([(one["words"], one["given"]) for one in said], [([1, *map(ord, "zaaaa")], 3), ([1, *map(ord, "ybbbb")], 3)])
            self.assertEqual({one["temperature"] for one in heard}, {0.6})
            with self.assertRaisesRegex(ValueError, "says 400: .*too long for me"):
                tool(*order, "--length", 4)
        server.shutdown()
        server.server_close()

    def test_public_text_and_own_answers_are_told_apart(self) -> None:
        """Two rows of prose, two of law, one of answers: the set names the last kind as the model's own. At every place theirs costs 1 and ours 0.5 in prose, 0.7 in law, 0.1 in the
        answers: 40 % less on public text, 90 % on own answers, 1 - 2.5 / 5 over all. A kind that is alone in its half has no line of its own."""
        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            asked = [{"split": "test", "kind": kind, "source": f"{kind}#{i}", "text": "word " * 9} for kind in ("prose", "law") for i in range(2)]
            (at / "documents.jsonl").write_text("".join(json.dumps(one) + "\n" for one in asked))
            (at / "said.jsonl").write_text(json.dumps({"kind": "talk", "source": "talk#1", "words": list(range(8)), "given": 1}) + "\n")
            rows = ("texts", "rows", "--model", at, "--documents", at / "documents.jsonl", "--split", "test", "--length", 8, "--out", at / "test.safetensors", "--answers", at / "said.jsonl")
            with mock.patch.object(sets, "tokenizer_of", return_value=lambda text: mock.Mock(input_ids=[ord(letter) for letter in text])):
                tool(*rows)
                (at / "wrong.jsonl").write_text((at / "said.jsonl").read_text().replace("talk", "law"))
                with self.assertRaisesRegex(ValueError, "law: both"):
                    tool(*rows[:-1], at / "wrong.jsonl")
            (at / "judge" / "test").mkdir(parents=True)
            for name, costs in (("theirs", [1] * 5), ("ours", [0.5, 0.5, 0.7, 0.7, 0.1])):
                np.savez(at / "judge" / "test" / f"{name}.npz", kl=np.repeat(np.array(costs)[:, None], 8, 1))
            said = tool("judge", "compare", "--texts", at / "test.safetensors", "--out", at / "judge", "--pair", "theirs", "ours")[1]
            shares = {line[:12].strip(): float(line.split(": ")[1].split()[0]) for line in said.splitlines()[:-1]}
            counts = 8 + 8, 8 + 8, 7  # the last word of a conversation foretells nothing
            whole = 100 * (sum(count * cost for count, cost in zip(counts, (0.5, 0.7, 0.1))) / sum(counts) - 1)
            self.assertEqual(shares, {"prose": -50.0, "law": -30.0, "public text": -40.0, "own answers": -90.0, "all": round(whole, 1)})

    def test_only_what_the_model_says_counts(self) -> None:
        """Three words are given and three said: the places before the fourth, fifth and sixth word count. The last word of a conversation foretells nothing."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "answers.jsonl")
            path.write_text((json.dumps({"kind": "chat", "words": [1, 2, 3, 4, 5, 6], "given": 3}) + "\n") * 2)
            self.assertEqual([(w, c) for _, w, c, _ in sets.packed(path, 8)], [([1, 2, 3, 4, 5, 6, 1, 2], [0, 0, 1, 1, 1, 0, 0, 0])])


class Engine(InAFolder):
    def test_loss_and_speed_of_a_server(self) -> None:
        """A server that gives the word w a chance of e^(-w/10), and takes 2 or 4 thousandths of a second for a word: so the loss is a tenth of the mean of the words that follow, and the
        slow one writes half as fast."""
        def server(wait: float) -> str:
            class Server(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    self.answer(json.dumps({"data": [{"id": "it"}]}))

                def answer(self, *lines: str) -> None:
                    self.send_response(200)
                    self.end_headers()
                    for line in lines:
                        self.wfile.write(line.encode())

                def do_POST(self) -> None:
                    asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if "messages" in asked:
                        question = int(asked["messages"][0]["content"].split()[0])
                        words = f"{question} and 1 make {question + 1:,}.00 in all." if question % (2 if wait > 0.003 else 10) else "I cannot"
                        return self.answer(json.dumps({"choices": [{"message": {"content": words}, "finish_reason": "stop" if question else "length"}]}))
                    if not asked.get("stream"):
                        return self.answer(json.dumps({"choices": [{"prompt_logprobs": [None, *({str(w): {"logprob": -w / 10}} for w in asked["prompt"][1:])]}]}))
                    self.answer()
                    for _ in range(asked["max_tokens"]):
                        time.sleep(wait)
                        self.wfile.write(b'data: {"choices": []}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")

                def log_message(self, *_: Any) -> None:
                    pass

            class Door(http.server.ThreadingHTTPServer):
                request_queue_size = 128  # five by default: of sixteen that knock at once on a busy machine, one is now and then turned away

            here = Door(("127.0.0.1", 0), Server)
            threading.Thread(target=here.serve_forever, daemon=True).start()
            self.addCleanup(here.server_close)
            self.addCleanup(here.shutdown)
            return f"http://127.0.0.1:{here.server_port}"

        tokens, counted = words(4, 300), torch.ones(4, 300, dtype=torch.uint8)
        counted[1, :150] = 0
        test = self.at / "test.safetensors"
        save_file({"tokens": tokens.int(), "counted": counted}, test)
        test.with_suffix(".json").write_text(json.dumps({"kinds": ["prose", "code", "prose", "code"]}))
        follow = tokens[:, 1:].double() / 10
        want = {"prose": float(follow[[0, 2]].mean()), "code": float(torch.cat((follow[1, 150:], follow[3])).mean())}
        judged = self.at / "judged" / "test"
        judged.mkdir(parents=True)
        np.savez(judged / "fast.npz", loss=np.concatenate((follow.numpy() - 0.25, np.full((4, 1), np.nan)), 1))
        fast, slow = f"fast={server(0.002)}", f"slow={server(0.004)}"
        said = self.do("engine", "loss", "--texts", test, "--judged", self.at / "judged", fast)
        self.assertIn(f"over {4 * 299 - 150} places; prose {want['prose']:.4f}, code {want['code']:.4f}", said)
        self.assertIn("+0.2500 by the engine; of single texts at most +0.2500", said)
        self.do("engine", "speed", "--texts", test, "--laps", 1, "--read", 200, "--out", self.at / "laps.json", slow, fast)
        laps = json.loads((self.at / "laps.json").read_text())
        self.assertEqual(list(laps), ["1 chat, 256 words each", "16 chats, 128 words each", "200 words read"])
        self.assertAlmostEqual(laps["1 chat, 256 words each"]["fast"][0] / laps["1 chat, 256 words each"]["slow"][0], 2, delta=0.5)
        # One after the other: what the file of the first says stands beside the second.
        self.do("engine", "speed", "--texts", test, "--laps", 1, "--read", 200, "--out", self.at / "first.json", slow)
        said = self.do("engine", "speed", "--texts", test, "--laps", 1, "--read", 200, fast, "--beside", self.at / "first.json")
        self.assertAlmostEqual(float(said.split("Over all starts")[1].split("against slow ")[1].split()[0]), 100, delta=50)
        with self.assertRaisesRegex(ValueError, "same --read"):
            tool("engine", "speed", "--texts", test, "--read", 100, fast, "--beside", self.at / "first.json")
        # Theirs, ours, ours, theirs: medians 12 and 8, 22 and 20, so 21 for 10, and starts at most half as much again. Then 12 and 10 for 12 and 8: a tenth more, which starts that lie
        # as far apart cannot bear.
        for ours, change, word in ((([22, 20, 24], [20, 20, 20]), "+110.0 %, starts", 1), (([12, 12, 12], [10, 9, 11]), "+10.0 %, INCONCLUSIVE: starts", 1), (([12],), "+0.0 %, one start", 0)):
            runs = [{"writing": {name: laps}} for name, laps in (("theirs", [12, 13, 11]), *(("ours", laps) for laps in ours), *([("theirs", [8, 8, 8])] * word))]
            first, second = (" ".join(line.split()) for line in engine.over_starts(runs))
            self.assertEqual(first, "writing theirs 12.0, 8.0 words a second" if word else "writing theirs 12.0 words a second")
            self.assertIn(f"against theirs {change}", second)
            self.assertEqual(second.endswith("lie up to 50.0 % apart"), bool(word))
        # Twenty sums, 0 + 1 to 19,000 + 1. The fast one fails at every tenth, the slow one at every second: eight that only one can, which a coin parts so 2 times in 256.
        (self.at / "sums.jsonl").write_text("".join(json.dumps({"question": f"{i if i < 19 else 19001} and 1?", "answer": f"Add 1.\n#### {i + 1 if i < 19 else '19,002'}"}) + "\n" for i in range(20)))
        said = self.do("engine", "sums", "--questions", self.at / "sums.jsonl", fast, slow).splitlines()
        self.assertEqual(said, ["fast: 18 of 20 right, 1 cut off", "slow: 10 of 20 right, 1 cut off; 0 right that the first had wrong, 8 the other way: a difference (by chance 1 times in 100)"])
        # Two chats of five words: eight after the first ones, between second 1.0 and 3.5. A hundred words read before the first came after two seconds.
        times = mock.Mock(write=mock.Mock(side_effect=[(0.0, 1.0, 3.0), (0.5, 1.5, 3.5), (0.0, 2.0, 2.0)]))
        self.assertAlmostEqual(engine.Work(2, 10, 5).lap(times, lambda chat: []), 3.2)
        self.assertAlmostEqual(engine.Work(1, 100, 1).lap(times, lambda chat: []), 50)


class Others(unittest.TestCase):
    def test_quants_that_do_not_name_their_base_are_found_by_their_name(self) -> None:
        """Two calls to the hub: one by the base, one by the name. A finetune that is no quant, and the model itself, are not listed; the most used comes first."""
        one = lambda name, uses, *tags: {"id": name, "downloads": uses, "tags": list(tags), "lastModified": "2026-12-22T00:00:00"}
        hub = {"filter=base_model:quantized:maker/M-1": [one("a/M-1-NVFP4", 5, "license:mit")], "search=M-1%20nvfp4": [one("maker/M-1", 99), one("a/M-1-NVFP4", 5), one("b/M-1-tuned", 50), one("c/M-1-round-NVFP4", 7)]}
        with mock.patch.object(others, "get", side_effect=lambda url: json.dumps(next(got for ask, got in hub.items() if ask in url)).encode()):
            _, said = tool("others", "list", "maker/M-1", "--form", "nvfp4")
        self.assertEqual([line.split("huggingface.co/")[1] for line in said.splitlines() if "huggingface.co/" in line], ["c/M-1-round-NVFP4  (by its name only)", "a/M-1-NVFP4"])
        self.assertIn("1 quants name maker/M-1 as their base, by form: nvfp4 1. 1 more only bear its name", said)

    def test_a_retrained_quant_is_told(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name, more in (("a", 0.0), ("b", 0.0), ("c", 1e-3)):
                Path(folder, name).mkdir()
                save_file({"norm.weight": torch.ones(8), "x.input_layernorm.weight": torch.ones(8) + more, "x.weight_scale_2": torch.tensor([more])}, f"{folder}/{name}/model.safetensors")
            of = lambda name: others.Far(others.Folder(Path(folder, name)))
            self.assertEqual((others.same(of("a"), of("b")), others.same(of("a"), of("c"))), ((2, 2, 2), (1, 2, 2)))

    def test_plain_rounding_is_told_from_better(self) -> None:
        """Quants of one matrix by hand: plain by a makers' tool that rounds a fiftieth of the codes otherwise, in llm-compressor's names, and one with searched scales."""
        torch.manual_seed(3)
        weight = torch.randn(64, 256) * 0.02 * torch.rand(64, 1).exp()
        plain, better = searched(weight, plain=True), searched(weight)
        codes = plain.codes.clone()
        codes.view(-1)[::50] ^= 1
        packed = {"q.weight_packed": codes[:, 0::2] | codes[:, 1::2] << 4, "q.weight_scale": plain.scales.view(torch.float8_e4m3fn), "q.weight_global_scale": torch.tensor([1 / plain.matrix_scale])}
        norm = {"norm.weight": torch.ones(8)}
        with tempfile.TemporaryDirectory() as folder:
            for name, held in (("original", {"q.weight": weight}), ("theirs", packed), ("better", better.published("q")), ("full", {"q.weight": weight.half()})):
                Path(folder, name).mkdir()
                save_file({key: value.contiguous() for key, value in (held | norm).items()}, f"{folder}/{name}/model.safetensors")
            said = {name: tool("others", "same", f"{folder}/original", f"{folder}/{name}")[1] for name in ("theirs", "better", "full")}
        self.assertIn("98 % of its codes and 100 % of its scales are those of plain rounding: the makers' plain rule", said["theirs"])
        self.assertIn("judge it", said["better"])
        self.assertNotIn("plain rounding", said["full"])

    def test_experts_are_found_in_the_bank_the_maker_keeps_them_in(self) -> None:
        """Four experts in one tensor there, each for itself in the quant, the last two rounded with searched scales: half of the scales and more are plain. Under names nobody knows
        the rule cannot be told, and that is said."""
        torch.manual_seed(3)
        bank = torch.randn(4, 64, 256) * 0.02 * torch.rand(4, 64, 1).exp()
        made = [searched(one, plain=i < 2) for i, one in enumerate(bank)]
        norm = {"norm.weight": torch.ones(8)}
        with tempfile.TemporaryDirectory() as folder:
            for name, held in (("original", {"x.mlp.experts.down_proj": bank}), ("quant", {key: value for i, one in enumerate(made) for key, value in one.published(f"x.mlp.experts.{i}.down_proj").items()}),
                               ("other", made[0].published("y.lin"))):
                Path(folder, name).mkdir()
                save_file({key: value.contiguous() for key, value in (held | norm).items()}, f"{folder}/{name}/model.safetensors")
            _, said = tool("others", "same", f"{folder}/original", f"{folder}/quant")
            status, unknown = tool("others", "same", f"{folder}/original", f"{folder}/other")
        alike = [float((one.scales == searched(weight, scale=one.matrix_scale, plain=True).scales).float().mean()) for one, weight in zip(made, bank)]
        self.assertEqual(alike[:2], [1, 1])
        self.assertIn(f"{100 * sum(alike) / 4:.0f} % of its scales are those of plain rounding", said)
        self.assertEqual((status, "INCONCLUSIVE, by which rule" in unknown), (3, True))


if __name__ == "__main__":
    unittest.main()
