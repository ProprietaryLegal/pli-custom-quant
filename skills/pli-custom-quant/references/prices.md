# Price, round and judge any Transformers model

`scripts/requant.py` turns original weights into NVFP4, MXFP4 or FP8. One layer is in memory at a time and the maker's own code runs, so dense models, fused expert banks and unusual attention all pass the same way. Install [requirements-models.txt](https://github.com/ProprietaryLegal/pli-custom-quant/blob/main/requirements-models.txt).

```sh
R="python3 scripts/requant.py"; M="--model $MODEL --device cuda:0 --fast"     # a processor: leave out the last two
$R texts fetch --out documents.jsonl                                          # or write your own, a line a text
for s in fit test; do
  $R texts answers $M --documents documents.jsonl --split $s --out answers-$s.jsonl --rows 8
  $R texts rows --model $MODEL --documents documents.jsonl --split $s --answers answers-$s.jsonl --out $s.safetensors
done
$R prices $M --texts fit.safetensors --out squares
$R make   $M --squares squares --rule both --out both                         # and plain, spoiled for the judge's trial
$R checkpoint --model $MODEL --made both --out public
```

`fit` and `test` come from different collections; `texts` refuses a source that is in both. A model without a chat form has no `answers`. [Then judge](proof.md#try-the-judge-first).

## Price

At every place a word is drawn from the original's own chances, and what it sends back is caught on both sides of every matrix. From those two squares follows what any error of the matrix costs, in **nats of KL a place**: one unit for an expert, a query matrix and the head.

`prices` prints the kinds of matrices, dearest first, by nats for each GB that four bits save. **Leave alone** the top of that list, as far as the budget allows. Routers, head and table of words are kept by default.

Know its limits:

- It is right for small errors. In our test on small random models it foretold the KL of a change within 15 percent on average, single matrices within a factor of two.
- Whole quants cost more than the sum: see the last column under [Measured](#measured).
- **It does not see an expert exchanged for another.** A changed router input can do that. The judge does see it.
- **It cannot choose between ways of rounding.** Squares flatter the rule that was fitted to them, up to four times ([F4](findings.md#findings)). Settings are chosen by the judge.

## Choose

`make --forms nvfp4,fp8 --budget BYTES` gives each lot of matrices one form, or keeps it, so that all weights fit and the nats are fewest. Matrices that engines join (queries, keys and values; gate and up) are one lot with one matrix scale. For several cards or time limits put the prices into [allocate.py](fit.md#choose-together).

## Round

A form with a scale for every small block leaves two choices: the scale, and where a rounding error goes.

| `--rule` | What it does |
|---|---|
| `plain` | The largest weight of a block sets its scale. Most published quants. |
| `searched` | Every scale that can win is tried; errors weigh by what the column reads. |
| `one` | Searched, and each error is made good by the columns still to come (GPTQ). |
| `both` | The same, and by the rows still to come, weighed by what the answers feel (YAQA). |

@@MEASURED@@

## Rare experts

@@RARE@@

## Publish

`checkpoint` writes the original with its matrices exchanged, in NVIDIA Model Optimizer's form: `weight` with two codes a byte, `weight_scale` in E4M3, `weight_scale_2`, and in `config.json` a declaration that weights are rounded and activations are not. Every tensor is read back. `--like PUBLISHED_QUANT` holds names, types and shapes against a quant of the same model that is known to load.

@@LIKE@@

FP8 matrices beside NVFP4 ones are declared layer by layer; vLLM reads that for dense layers, not for experts. MXFP4 has no declaration we could check, so `checkpoint` refuses it.

## Time and room

- **Disk:** 2 × (rows² + columns²) bytes a matrix for the squares.
- **Card:** one layer, twice that much for its squares, one batch. MEASURED: 2.4 GiB for Qwen3-0.6B.
- **Host:** what every layer reads, 4 bytes × places × width × layers. `--every 6` keeps a sixth and walks forward twice.
- **Rounding on a card:** compile [rounding.cu](../scripts/rounding.cu) as its head says and pass `--program`. @@SPEED@@
- **Refused, loudly:** models whose layers share more than they hand on, weights in an unknown form, layers that are not in one list.
