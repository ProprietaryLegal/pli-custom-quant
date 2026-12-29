# SPDX-License-Identifier: Apache-2.0
"""python3 -m unittest test_requant    On a processor alone, without network. What is expected comes from the forms' definitions, from trying every way there is, from
Transformers' own whole model, from a published file and from changing a model and measuring. A card's program is tried if ROUNDING_SO names it."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import others
import requant
import texts as sets
from checkpoint import tied_heads
from fourbit import FORMS, LEVELS, MXFP4, NVFP4, Blocks, code_value, codes_of, eight, nearest_code, searched, spoiled
from make import choose, joined
from prices import Squares, average, folded, unfolded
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


def texts_in(path: Path, tokens: torch.Tensor, kinds: list[str] | None = None) -> Path:
    save_file({"tokens": tokens.int(), "counted": torch.ones_like(tokens, dtype=torch.uint8)}, path)
    path.with_suffix(".json").write_text(json.dumps({"kinds": kinds or ["prose"] * len(tokens)}))
    return path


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


class Whole(unittest.TestCase):
    """The way from a model to a checkpoint, as a person goes it."""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.at = Path(self.folder.name)

    def do(self, *words_: object) -> str:
        status, said = tool(*words_)
        self.assertEqual(status, 0, said)
        return said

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
            said = self.do("judge", "compare", *judge, "--pair", "plain", "both").splitlines()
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

    def test_a_judge_that_was_never_tried_gives_no_verdict(self) -> None:
        model, test = model_in(self.at, "qwen3"), texts_in(self.at / "test.safetensors", words(4))
        judge = ("--model", model, "--texts", test, "--out", self.at / "judge")
        self.do("judge", "original", *judge)
        rule = Path(__file__).resolve().parents[1] / "templates" / "rule.json"
        status, said = tool("judge", "quant", *judge, "--name", "itself", "--quant", model, "--rule", rule)
        self.assertEqual(status, 3)
        self.assertIn("not been tried", said)


class Texts(unittest.TestCase):
    def test_a_source_is_in_one_split(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "documents.jsonl")
            path.write_text("".join(json.dumps({"split": split, "kind": "prose", "source": f"one book#{i}", "text": "x"}) + "\n" for i, split in enumerate(("fit", "test"))))
            with self.assertRaisesRegex(ValueError, "splits"):
                sets.documents(path, "fit", False)

    def test_only_what_the_model_says_counts(self) -> None:
        """Three words are given and three said: the places before the fourth, fifth and sixth word count. The last word of a conversation foretells nothing."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "answers.jsonl")
            path.write_text((json.dumps({"kind": "chat", "words": [1, 2, 3, 4, 5, 6], "given": 3}) + "\n") * 2)
            self.assertEqual([(w, c) for _, w, c, _ in sets.packed(path, 8)], [([1, 2, 3, 4, 5, 6, 1, 2], [0, 0, 1, 1, 1, 0, 0, 0])])


class Others(unittest.TestCase):
    def test_a_retrained_quant_is_told(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name, more in (("a", 0.0), ("b", 0.0), ("c", 1e-3)):
                Path(folder, name).mkdir()
                save_file({"norm.weight": torch.ones(8), "x.input_layernorm.weight": torch.ones(8) + more, "x.weight_scale_2": torch.tensor([more])}, f"{folder}/{name}/model.safetensors")
            of = lambda name: others.Folder(Path(folder, name))
            self.assertEqual((others.same(of("a"), of("b")), others.same(of("a"), of("c"))), ((2, 2, 2), (1, 2, 2)))


if __name__ == "__main__":
    unittest.main()
