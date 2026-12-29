<!-- PLI Labs, Apache-2.0. Adapted from PLI Volta Builder and Volta V100 research. -->
# Measure the machine and price a layout

Run from the skill directory with Python 3.10+ and NumPy 1.24+. These commands use the processor.

```sh
python3 scripts/machine.py --self-test
python3 scripts/machine.py inventory --drive .
python3 scripts/machine.py copy --mib 64
python3 scripts/machine.py budget templates/measurements.json
python3 scripts/machine.py bench --shape 384 5120 --rows 1 6 --forms f32 i8
```

## 1. Measure available space and links

Check the pack drive for the source, temporary shards and finished weights. Check available RAM and job limits against the largest live shard, fitting buffers and offloaded weights.

Only the authorized operator runs card commands, through the owner's launcher. Leave other jobs and settings alone. Stop on card errors. Keep logs local. Record UTC, model, driver, engine revision, power settings and load.

```sh
python3 scripts/machine.py inventory --drive . --nvidia
python3 scripts/machine.py copy --mib 64 --kernel local.py --forms device peer
```

Write `local.py` using the contract below. NVIDIA link columns follow device order. Other vendors can supply free bytes and links from their tools. Take the lowest free reading before loading under normal background load. Cap it by the owner's remaining allowance.

Check both directions of each link, including paths through host memory. Try a buffer larger than cache and real transfer sizes. The 64 MiB above is a trial size. Record which kernel actually reads each format and shape. Missing measurements stay **INCONCLUSIVE**.

## 2. Price each device

**Capacity alone.** If target speed, bandwidth or read counts are unknown, leave the timing assessment inconclusive. For a single-device weight estimate, give `quant.py run` the nominal bytes as `--budget` and all other allowances as `--reserve`. The resulting `pack/manifest.json` gives `limit` after reserves and `weight_bytes` including the fixed trunk. Subtract the latter from the former for projected spare bytes. Price any expanded weights separately. See the [24 GB example](run.md#when-the-original-fits-easily). Never substitute processor speeds for card measurements.

**With a time target and measurements.** Copy [measurements.json](../templates/measurements.json) to a local plan. Set `source` to the conditions and basis of each figure. Run `python3 scripts/machine.py budget plan.json`.

- Label each device and stage. From available bytes reserve full chats, drafter, buffers and margin. Include graphs, communication, allocator overhead and repacking peaks. Add named reserves as needed.
- Enter local `[outputs, inputs]` after sharding. Group gate, up and down for an expert. Dense models can use one item per matrix shape. Charge replicas in full and tied storage once. List embeddings and head separately.
- `count` records live on this device. `reads` counts whole records streamed per step, including rereads. For partial lookups price individual rows. Split different widths into separate items.
- Each form gives `tile` as `[outputs, inputs, bytes including scales]`. Round both axes up to whole tiles, add `fixed_bytes` per matrix and round to `align_bytes`. For irregular packs use `bytes` instead, one observed resident size per matrix. Compare `matrix_bytes` and `unit_bytes`. Set `use` to the chosen form.
- A step gets `1e6 × tokens_per_step / target_tokens_s` microseconds. Count accepted tokens per round with a drafter. Price prompt chunks separately. Estimate each device's time as `read_bytes / (1000 × read_GB_s)`. For mixed forms, divide bytes by the sum of median microseconds times calls, then by 1000 to get effective GB/s. Parallel ranks take the maximum. Stages add. Include nonoverlapping work in `other_us`.

Negative `slack_bytes` or `slack_us` means change the split, widths or target. Confirm a fit by rehearsing full chats and timing the server.

### Memory that is not a card's own

On a DGX Spark or a Mac the card and the processor share one memory. Beside a card, tables of which a step reads only a few rows (Engram, n-gram tables) may lie in RAM or on a drive. Use [shared-memory.json](../templates/shared-memory.json):

- `memories` names each shared one with `free_bytes` and reserves for `system` and `margin`. Take the lowest `available_ram_bytes` that `inventory` shows under normal load.
- A device with `"memory": "ram"` in place of `free_bytes` draws its weights, chats and buffers from there. `inventory --nvidia` marks such a card `shared`. On a Mac `card_limit_bytes` is what the card may hold.
- `tables` lie in one of the memories. Give rows, bytes a row, rows read a step, how many wait `at_once`, the wait and the speed. Measure both with small random reads, never with a copy.

In the example the table is 40 percent of the model and is read 12 rows a step. On the drive the plan fits with 23 GB to spare. Set its `memory` to `ram` and it misses by 28 GB. Prices and rounding leave such tables alone: a wrong row is read as rarely as its word is said.

### Check the template by hand

The [PLI tensor census](https://github.com/ProprietaryLegal/volta-v100-research/blob/370333085eb77fc6b0fb2c2aaf3df9fb0b65f86d/research/volta/deepseek-v4.1-flash/TENSOR_CENSUS.md) gives DeepSeek-V4.1-Flash shapes, scales and splits. This **estimate** covers only expert weights on one of four parallel ranks in layers 0 through 12.

- Width is 2304 / 4 = 576. Three matrices of 576 × 5120 weights at 17 bytes per 32 FP4 weights with scale give 4,700,160 bytes per expert. Keep 13 × 384 and read 13 × 6 for one token.
- Each shared block takes 8,856,000 bytes at 1025 bytes per 32 × 32 FP8 tile with scale. Keep and read 13. FP16 alternatives cost two bytes per weight.
- Use the census's approximate 29.5 GiB allowance. Put its low estimate of 2 GiB for cache and workspace together under `buffers`. Other reserves are zero here. Chosen records use 23,578,326,720 bytes.
- Try one token in 10 ms, or 100 tokens/s. At the [V100 data sheet rate](https://github.com/ProprietaryLegal/volta-v100-research/blob/370333085eb77fc6b0fb2c2aaf3df9fb0b65f86d/method/kernel-building.md#step-1-size-it-before-you-build-it) of 900 GB/s, streaming 481,740,480 bytes takes 535.2672 microseconds. Other time is excluded. Replace these assumptions for your server.

## 3. Time the real kernels

The CPU example uses the census router shape and bounded integers in FP32 or signed bytes accumulated in INT32. For decisions use real weights and local inputs. The [eight-card study](https://github.com/ProprietaryLegal/volta-v100-research/blob/370333085eb77fc6b0fb2c2aaf3df9fb0b65f86d/optimizations/volta-8x-amplify.md) motivates six rows for speculative decode and groups up to 64 for reading. Add your row counts, tile tails and reverse shapes.

```sh
python3 scripts/machine.py bench --kernel local.py --forms fp4 fp16 \
  --shape 576 5120 --rows 1 6 64 --warmup 2 --repeats 9
```

**Adapter contract.** `--kernel` executes a trusted Python file in process. Wrap the actual runtime.

- `prepare(form, rows, out, inp)` returns `x, decoded, record_bytes, reset, launch, sync, read`. Supply NumPy inputs `[rows, inp]` and independently decoded weights `[out, inp]` from the exact packed record. Keep inputs and source weights fixed across forms. Pack and allocate here.
- `prepare_copy(form, src)` gets a read-only byte vector. Return `reset, launch, sync, read`. Select the path by form and stage the source in advance.
- Callbacks take no arguments. `reset()` poisons the destination and can evict cached weights. `sync()` waits for all participating streams. The clock covers `launch()` and the following `sync()`. `read()` returns the completed NumPy result `[rows, out]` or destination byte vector.

Set the rule before timing. The reference is FP64 `x @ decoded.T`. Defaults require exact values. For reordered sums set `--rtol R --atol-rms A`. Every error must satisfy `abs(error) ≤ R × abs(reference) + A × rms(reference)`. Accepting half scale is inconclusive. Warmups and repeats must be finite and repeat bitwise. Copies must match every byte.

Use at least one warmup and three repeats. The tool reverses order on alternate laps. GB/s counts one record or copy payload per median call. Record cache conditions and discard contended runs. Exit 1 means wrong output or missed budget, 2 invalid input, 3 inconclusive.

**Handoff.** Send [PLI Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder/tree/db793e0d4384abe008cb9c0eb0bf2fac9ea2e023/skills/pli-volta-builder) the link map, permitted layer cuts, limits, records and laps. Use its layout phase, `mem_sampler.py` and time budget phase. For missing or slow readers use phase 7 and `templates/KERNEL-BRIEF.md`. Check broken variants with `kernel_judge.py`, replay a layer with `speed_band.py laps`, then [test the server](https://github.com/ProprietaryLegal/volta-v100-research/blob/370333085eb77fc6b0fb2c2aaf3df9fb0b65f86d/method/kernel-building.md#step-7-only-the-end-to-end-ab-decides).
