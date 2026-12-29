# Packs of 2 to 9 bits on a processor

For NVFP4, MXFP4 or FP8 of a model of Transformers take [the run of requant.py](prices.md#the-commands). This page is `quant.py`: every width from 2 to 9 bits, a small Mixtral or your own captures, no card.

The core tools use Python 3.10+, NumPy 1.24+ and SciPy 1.11+. For live Mixtral use Python 3.11 or later with the tested Transformers release. The optional path also needs PyTorch, Transformers with fused Mixtral experts, safetensors and the checkpoint’s tokenizer dependencies. Install from the repository root with `python3 -m pip install -r requirements-models.txt`. Run the rest here from `skills/pli-custom-quant`. Installed copies have the same layout. Use an isolated environment and the CPU build of PyTorch when no accelerator is needed.

## Local exercises

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=$(mktemp -d)
python3 scripts/calibrate.py --check templates/public.json
python3 scripts/quant.py run toy "$RUN/moe" --budget 26000 --bits 3,4,5,8
python3 scripts/quant.py run dense-toy "$RUN/dense" --budget 9800 --bits 3,4,8,9
python3 scripts/quant.py verify "$RUN/moe/pack"
```

These budgets exercise the code. For the toy MoE, two 32 × 32 FP32 tables and two 4 × 32 routers take 9,216 bytes. Each of eight experts holds three 32 × 32 matrices. At four bits a matrix needs 512 code bytes, 32 factors and 128 bytes of powers. Total 25,344 bytes. The remaining 656 bytes can pay for one more bit on one expert at 384 bytes. [Tests](../tests/run_all.sh) also try one byte below the all-three-bit minimum.

## Trained Mixtral

A small public choice is [shibatch/tinymoe2m](https://huggingface.co/shibatch/tinymoe2m/tree/5ffb36a71066835f3e14709902831c7fe637caa5/hf). If the owner has authorized a download, fetch **only the hf subfolder**, pinned to the revision below. Otherwise use the supplied local folder. Never run repository model code. This loader reads local safetensors.

```sh
RUN=$(mktemp -d)
MODEL="$RUN/model"
mkdir "$MODEL"
base=https://huggingface.co/shibatch/tinymoe2m/resolve/5ffb36a71066835f3e14709902831c7fe637caa5/hf
for f in config.json model.safetensors tokenizer.model tokenizer_config.json special_tokens_map.json
do
  curl -fLsS "$base/$f" -o "$MODEL/$f" || exit 1
done
(cd "$MODEL" && echo 'c67371ef508c3f071a4dc598fe263aa3058c02af631bd5c2dfedb1dae2387ee3  model.safetensors' | sha256sum -c -)
```

For your own checkpoint set `MODEL` to the folder with its config, tokenizer and safetensors. Confirm your runtime exposes `model.layers[l].mlp.experts` with fused gate/up, down and the selected router weights. Tested on Python 3.12.14 with Transformers 5.22.1, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.17.1 and the pinned model. The whole FP32 copy must fit host RAM for this path. For larger models use [requant.py](prices.md), which holds one layer, or [layer captures](formats.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 scripts/quant.py run mixtral "$RUN/mixed" --checkpoint "$MODEL" \
  --bits 3,4,8 --budget 2500000 --save-rows
python3 scripts/quant.py verify "$RUN/mixed/pack"
cat "$RUN/mixed/report.json"
printf '%s' 'Alice was beginning to get very tired' > "$RUN/smoke.txt"
python3 scripts/quant.py answer "$MODEL" "$RUN/mixed/pack" "$RUN/smoke.txt" --length 24
```

The smoke prefix is from Carroll, also in the fit set. Use it only to check generation. Reserve other prompts to judge answers.

The illustrative 2,500,000-byte cap forces a choice. This model’s [configuration](https://huggingface.co/shibatch/tinymoe2m/blob/5ffb36a71066835f3e14709902831c7fe637caa5/hf/config.json) gives 3 layers × 4 experts × 3 matrices × 128 × 352 weights. The remaining 330,112 of 1,952,128 parameters take 1,320,448 bytes in the FP32 reference. For a machine limit use available **bytes** as `--budget`, subtract runtime costs once with `--reserve`, and record any tighter file-size target separately. If the original fits, keep it as a control. Try `--bits 4,8,9` for a high-quality compressed copy. Include `32` to let the allocator keep any FP32 original. Decide which operating point matters before opening the test panel.

## When the original fits easily

If given just a card size, report the nominal ceiling separately and label any assumed context, chat count, reserves and target. Do not invent a speed requirement. On a nominal 24 GB machine this example has ample weight capacity even at 7,808,512 original FP32 bytes. Keep that control. For a requested compressed copy minimize measured loss among supported compressed widths. Without a tighter constraint every expert may take the same form. Use a tighter limit only as an explicit additional goal.

As an illustration, reserve one full 4,096-token sequence at two FP32 key/value tensors × three layers × two heads × 64 elements per head. That is 12,582,912 bytes by the linked config. With an assumed GiB each for buffers and margin and no drafter, the illustrative reserve is 2,160,066,560 bytes. Replace it with real peaks. The CPU comparison uses no cache.

## Register a decision before scoring

For an actual decision use a **fresh panel** and this two-command route in place of the descriptive run above. Use Bash. Point `RULE` at a reviewed copy of the rule and add `--texts` with your local split. The commands below use the tiny public examples and illustrative limits to demonstrate an inconclusive result. Set `RUN` and `MODEL` as above. The receipt goes outside the run folder.

```bash
RULE=templates/rule.json
job=(python3 scripts/quant.py run mixtral "$RUN/frozen" --checkpoint "$MODEL"
     --bits 4,8,9 --budget 24000000000 --reserve 2160066560)
"${job[@]}" --register "$RULE" > "$RUN/receipt"
# Record the receipt with the dated plan before the next command.
"${job[@]}" --check "$(cat "$RUN/receipt")"
```

Registration fits and seals the pack and writes `panel.txt` and `rule.json`. It scores no test text. The receipt binds the rule and ordered panel, including model identity, tokenization, vocabulary width, all scoring positions, settings and manifest. The check needs the same arguments and files. It reads the frozen pack and writes `report.json` with the [verdict](proof.md). An exit of 3 means inconclusive. If registration is invalid no new scores are written. Inspect the report before proceeding. For another runtime, use the [external scorer](proof.md).

### Recorded CPU example

PLI Labs ran the two commands above on 2026-12-26 with the pinned checkpoint, one CPU thread, the versions above, equal prose and verse shares, learned rounding and the supplied public excerpts. The solver selected nine bits on all twelve experts with the 24 GB allowance. Fixed weights plus records totaled 3,235,840 bytes. The following is the aggregate record from the resulting `report.json` after accounting for FP16 rounding in the reader.

| Kind | Matching choices / positions | Clear misses | Mean KL in nats |
|---|---:|---:|---:|
| Prose | 205 / 206 | 0 | 0.000296599 |
| Verse | 218 / 218 | 0 | 0.000068621 |

That is 423 matches in 424 positions. Giving the two kinds equal weight gives 99.76% agreement and 0.000183 nats KL. With just two texts per kind the illustrative rule required an **inconclusive** verdict. The tighter 2,500,000-byte exercise above is a separate operating point. These measurements cannot certify a GPU or a workload.

## Make a standalone copy

For the untied Mixtral checkpoint with fused Transformers expert banks, save the unchanged tensors and tokenizer alongside compressed records. These commands take the descriptive run as input. Both output directories must be new.

```sh
python3 scripts/quant.py bundle "$MODEL" "$RUN/mixed/pack" "$RUN/bundle"
du -sb "$RUN/bundle"
python3 scripts/quant.py expand "$RUN/bundle" "$RUN/expanded"
```

Keep the printed digest separately and check `bundle.json` against it before moving or unpacking the bundle. Only the bundle and reader are needed to expand. The expanded folder loads as a local Transformers checkpoint. Expansion needs memory and disk for all FP32 weights. The bundle contains model assets subject to their own terms. Never publish it as part of the skill. For other architectures `requant.py checkpoint` writes [NVFP4 others can load](prices.md#publish). Keep the base until a fresh load reproduces the decoded output.

## Read the output

* `run.json` binds source, calibration file, settings and program checksums. `candidates/` has each width’s bytes and private fit and judge counts and errors. Inspect `hits`, `weight`, `weight2` and `loss` by kind. `--save-rows` writes optional local arrays. No text is needed by the record reader.
* `pack/` is an **overlay**. Retain the exact unchanged base for the trunk and tokenizer. Each expert or dense projection has a record. Check `manifest.sha256` against an independently stored digest. The CLI checks file invariants and binds the overlay to the base on load. A manifest does not authenticate itself.
* `report.json` measures all positions, including the prediction after the final input. Its mean weights kinds equally. Read each kind and its sample size. `cpu-*.json` measures single-pass teacher forcing with expanded weights and tokenization. `answer` replays greedy generation without cache. Neither times a packed GPU kernel. Report the card fit as an estimate and speed as unmeasured until a real load and bench.
* For deployment use [the proof procedure](proof.md) on a larger, fresh panel. The public exercise is descriptive. A benchmark on these few excerpts cannot decide release quality.
