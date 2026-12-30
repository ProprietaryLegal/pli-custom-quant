# Encode for the reader you will actually use

## When the model exceeds RAM or card memory

For a causal model of Transformers this is solved: [requant.py](prices.md) reads one layer at a time from safetensors and runs the maker's own code, fused expert banks included. ESTIMATE for a dense model of 30B in 52 layers with `--fast`: a layer takes 30e9 × 2 / 52 = 1.2 GB; its squares, at 4 × (rows² + columns²) bytes a matrix and widths of 6,656 and 20,000, about 7 GB. One card of 24 GB is enough; a processor does it slowly.

For any other runtime use the original on CPU, a disk-backed checkpoint, or a pipeline that replays one layer at a time. Tokenize once locally. Preserve masks, positions, residuals, rotary state, attention caches, shared branches and any recurrence. Save input state to disk for a manageable document batch. Load one layer, run the full original layer on those inputs and write the next state. Hook only the layers needed for this pass. Check a short passage against the maker’s implementation before scaling up. Free the layer and reload the next. For final KL, stream both models over identical prefixes and score complete vocabulary blocks. Skipping a layer or swapping in a cheaper router changes the reference.

For several machines, assign each tuple of checkpoint, layer, expert and width to one writer. Stage locally if the shared drive cannot keep up. Hash captures before and after transfer. Process disjoint layers in parallel once their inputs are frozen. Give each worker the exact readers, environment and settings. Never pool logits or input rows from private jobs outside the approved machines.

## Add a model

[adapters.py](../scripts/adapters.py) is the model boundary. A live `Network` supplies a layout, stable base identity, unchanged resident bytes, `get` and `put` for a unit and `run(text, capture)` returning FP32 scores. For registered checks, `panel_input(text)` returns the ordered input indices and vocabulary width with exactly the same formatting. A unit is one linear projection or a SiLU expert in gate, up, down order, matrices shaped [output, input]. Verify transposes and activation clipping against the original. The toy and Mixtral adapters implement the complete live path. DeepSeek V4.1 reads one original expert at a time from the maker’s indexed MXFP4 checkpoint. It uses the original engine for routing and final inference. Other nonlinearities, variable routing and architectures require their actual function and layout checks. Never infer them from a model name.

For offline work, export `L00-prose.fit.npz` and `L00-prose.judge.npz`, and likewise for each layer and kind. Use NumPy arrays, no pickle. A hook on the real expert call can write a complete unpadded batch as follows. Concatenate batches of the same kind and split before writing.

```python
np.savez(file, x=x.astype("float32"), ids=selected.astype("int32"),
         weights=applied.astype("float32"))
np.savez(unit, gate=gate, up=up, down=down)
```

`x` is [rows, input width]. Both routing arrays are [rows, top-k]. A dense unit instead holds `weight` and uses one expert, one route, index zero and weight one. `--geometry` lists layers, experts per layer, top-k, input width and intermediate width (output width for one projection). For the [small Mixtral example](run.md), export layer 0, expert 0 from the live model and fit saved rows.

```sh
PYTHONPATH=scripts python3 - "$MODEL" "$RUN/unit.npz" <<'PY'
from pathlib import Path
import sys, numpy as np
from adapters import Mixtral
gate, up, down = Mixtral(Path(sys.argv[1])).get(0, 0).matrices
np.savez(sys.argv[2], gate=gate, up=up, down=down)
PY
python3 scripts/layer.py "$RUN/mixed/rows" "$RUN/options" --unit "$RUN/unit.npz" \
  --geometry 3 4 2 128 352 --layer 0 --expert 0 --bits 4,9 --shares '{"prose":1,"verse":1}'
```

Each output line gives an allocation option. Combine all units in [the planner](fit.md). For each chosen form take its matching binary record, check the receipt and place it in the engine’s layout. The offline tool ends at verified candidate records. The serving runtime must read them or use its matching native encoder.

## Select the target format

**Original 4-bit weights.** Retain the original bytes and scales for untouched records. MXFP4 packs two E2M1 values per byte, low nibble earlier, and one exponent for 32 consecutive values in the [DeepSeek encoder](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/main/convert/experts). Inspect the tensor index. An NVFP4 pack can instead use a scale per 16 and another tensor scale. [requant.py](prices.md#round) makes both from the original weights, with searched scales and errors passed on. A lossless fold needs an exact test of every decoded value, including signs and zero. A [verified example](lessons.md) does not generalize to arbitrary blocks. For offline DeepSeek pilot records replace `--unit` with `--deepseek "$ORIGINAL"`, use `--geometry 40 384 6 5120 2304` and actual rows. Source values are expanded for the pilot. Width 32 in the reference tool means FP32, never original packed MXFP4.

**What stays in BF16 needs twelve bits.** With one power of two a matrix 99.82 to 99.95 % of the weights come back exactly, the others with an error 126 dB below them (T48). That is a quarter fewer bytes to read, for nothing lost. We know of no published engine that reads it; it is worth a kernel where 8 bits cost too much.

**EXL3.** For production DeepSeek V4.1 use PLI’s [published converter and independent decoder](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/main/convert/experts) in a separate environment with exllamav3 1.7.4. Point `CONVERTER` at that folder. Its inputs are precisely the named safetensors below. The following example tries one expert with two bits on gate/up and three on down. Supply the actual document kinds. Run the GPU part only through the hardware owner’s launcher.

```sh
python3 scripts/layer.py "$ROWS" "$RUN/pilot" --only-export --exl-rows "$RUN/exl" \
  --geometry 40 384 6 5120 2304 --layer 0 --shares '{"prose":1,"verse":1}'
printf '%s\n' '[[0,0,2,3]]' > "$RUN/jobs.json"
python3 "$CONVERTER/encode.py" "$ORIGINAL" "$RUN/exl" "$RUN/jobs.json" "$RUN/encoded" --heavier ''
python3 "$CONVERTER/records.py" "$RUN/encoded" "$RUN/donor"
```

The conversion writes FP16 inputs and int32 choices with FP32 weights. `--shares` here names the kinds. The external encoder sets its own shares via `--heavier`. It also accounts for gate/up sensitivity, unlike the small CPU codec. Try gate/up and down pairs from 2 through 4 bits in **separate output roots** to avoid a stale completion marker. Compare independent decoded outputs on the same judge rows. Use the converter’s bank tools to reorder and split, then run their checks against the selected records. For another architecture, take the Gram, activation and checkpoint contract to that family’s exllamav3 support.

**GGUF.** For a supported architecture convert the original to the highest available intermediate precision with [llama.cpp](https://github.com/ggml-org/llama.cpp), generate an importance matrix on fit text only and quantize using that same build. Record the revision and check its help against the installed reader. Example for a supported CPU model with a local fit corpus and compiled tools on PATH

```sh
llama-imatrix -m "$BASE_GGUF" -f "$FIT_TEXT" -o "$RUN/imatrix.dat"
llama-quantize --imatrix "$RUN/imatrix.dat" "$BASE_GGUF" "$RUN/pilot.gguf" IQ3_XXS
```

For single experts in IQ2_XS or IQ3_XXS call ggml's block encoders record by record. Accumulate mean squared input per column on routed rows. Use the unweighted gated hidden vector for down. Test the byte count and relative output error of each projection. The whole-file example does not select individual slices of a fused tensor. Measure actual block costs including tables and alignment. Requantizing an already lossy file compounds its error. Other candidates include Q4_K_M, Q8_0, AWQ, GPTQ and FP8 where a real reader exists.

**Portable CPU records.** [precision.py](../scripts/precision.py) adapts PLI’s 8/9-bit dense rounding. The reference format supports signed 2 through 9 bits in groups of at most 32 inputs per output. For each matrix store one little-endian FP32 power of two per row, then one factor byte per row/group, then the row-major code stream, least significant bit at the lowest offset. For factor byte f use `(1 + (f % 32)/32) × 2^((f >> 5) − 7)`. Subtract `2^(bits−1) − 1` from each field. All ones is invalid. Multiply by the factor, round to FP16 and apply the row power in FP32. Start each matrix on a byte. Width 32 stores the original FP32 matrix without auxiliary fields. These records have their own decoder. They cannot be loaded as EXL3 or GGUF.

## Interrupt and resume

```sh
python3 scripts/quant.py run toy "$RUN/parallel" --budget 26000 --bits 3,4,5,8 --worker 0/2
python3 scripts/quant.py run toy "$RUN/parallel" --budget 26000 --bits 3,4,5,8 --worker 1/2
python3 scripts/quant.py run toy "$RUN/parallel" --budget 26000 --bits 3,4,5,8
```

The two worker commands may run on separate machines sharing a filesystem with atomic hard links. Each loads the reference, so choose offline jobs for a large model. The final command verifies receipts, computes any missing work and seals the manifest. Restart with identical inputs. On a conflict preserve evidence and use a new folder. Checksums detect damage. Record trusted digests separately, including the selected manifest and each upstream shard. Reopen the whole pack with the intended serving reader and compare each record to its independently decoded source before loading all ranks.
