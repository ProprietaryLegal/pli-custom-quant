# Price, round and judge any Transformers model

`scripts/requant.py` turns original weights into NVFP4, MXFP4, FP8 or INT8. One layer is in memory at a time and the maker's own code runs, so dense models, fused expert banks and unusual attention all pass the same way. Install [requirements-models.txt](https://github.com/ProprietaryLegal/pli-custom-quant/blob/main/requirements-models.txt). **For V100** `torch==2.10.0` from `https://download.pytorch.org/whl/cu128`, as we do, or a newer one from `.../whl/cu126`; for older cards `cu126` alone. [Other builds leave them out](https://github.com/pytorch/pytorch/releases/tag/v2.11.0).

## The commands

Save them as a script: with `set -e` no step starts without the one before it. **Never work in the skill's own folder:** with a file of yours in it, it can no longer be updated.

```sh
set -e
S=~/.claude/skills/pli-custom-quant                                           # Codex: ~/.codex/skills/pli-custom-quant
mkdir -p /own/disk/run && cd /own/disk/run
R="python3 $S/scripts/requant.py"
HF_HUB_DISABLE_XET=1 hf download ORG/MODEL --local-dir $MODEL                 # to the machine's own disk, in the background; look after a minute whether it grows
nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC -arch=all-major $S/scripts/rounding.cu -o rounding.so     # once: rounding on a card many times faster. A V100: nvcc of CUDA 12

$R untie --model $MODEL --out untied; MODEL=untied                            # only if config.json says "tie_word_embeddings": true (see The head)
M="--model $MODEL --device cuda:0 --fast"                                     # a processor: leave out the last two. A card others use: --memory 5 (GiB), in the list as well
$R texts fetch --out documents.jsonl                                          # or write your own, a line a text
# a 30B model wants more: fetch --each 100 --characters 12000 here and rows --length 2048 below. rehearse says from how many places a column learns
# too large for one card: start the original in the engine and add --server http://localhost:8000 to the next line; for V100 cards Volta Builder names the engines
for s in fit test; do $R texts answers $M --rows 8 --documents documents.jsonl --split $s --out answers-$s.jsonl; done
T="texts rows --model $MODEL --documents documents.jsonl"
$R $T --split fit   --answers answers-fit.jsonl  --out fit.safetensors
$R $T --split test  --answers answers-test.jsonl --out test.safetensors
$R $T --split aside --out aside.safetensors                                    # a few for the gauge
cp $S/templates/trials.json list.json                                         # then fill it in: the next section; "make": "--program rounding.so"
$R rehearse list.json --out rehearsal                                         # minutes: what fails, how long the rest takes
$R trials list.json                                                           # again after every change: it does only what is open
$R checkpoint --model $MODEL --made work/quants/ours --out public              # which form: see Publish
$R engine loss  --texts test.safetensors --judged work/judged ours=http://localhost:8001       # does the engine read what was judged?
$R engine speed --texts test.safetensors theirs=http://localhost:8002 ours=http://localhost:8001
```

The three sets come from different collections, for the judge must not know what was learnt from. A set names its collections; `trials`, `gauge` and `judge` stop where two sets share one, **also when two people made them** ([T54](trials.md)). A model without a chat form has no `answers`. `trials` calls `prices`, `gauge`, `make` and `judge`; each also works alone. **For a model under 2 GB leave out `rehearse`:** the list itself takes minutes.

## The list

`plain` and `spoiled` are always made and the judge is tried on them first. Worth a line besides:

| Quant | `make` | Why |
|---|---|---|
| searched | `--rule searched` | Cheap, and the yardstick of [the gauge](#the-damping) |
| ours | `gauged` | Both sides, with the damping this model asks for: the best of all trials in the same bytes |
| head | `gauged --head int8` | Faster: [the head](#the-head) is read whole for every word |
| more | `gauged --head int8 --forms nvfp4,int8 --budget +3%` | The best buy for closeness (T27, T36) |
| theirs | `"folder"` in place of `"make"` | The maker's quant, and the one of others that [is not plain](others.md): the bar |

INT8 and FP8 take the same room. [The engine and the card](#publish) say which it is.

Write `expect` before the run: percent of KL against another quant of the list. The book sets what came out beside it. **Everything stands in `work/BOOK.md`**; `trials list.json --show` says at any time what has ended, runs, is silent, died or failed.

The gauge runs once; `work/gauge.json` keeps its answer for every `gauged` quant. One list a card: a second beside it, or the rehearsal, and both may run out of memory.

**If a step fails,** its log is named, what does not need it goes on, and the same command takes it up again. A step without a word for five minutes is asked where it stands, and the answer is in its log.

**Several cards:** one process a card for `prices`, `gauge` and `make`; the judge takes one card. In the list:

```json
"options": {"prices": "--fast --device cuda:0,cuda:1", "make": "--program rounding.so --device cuda:0,cuda:1", "judge": "--fast --device cuda:0"}
```

**Several machines:** a folder all of them see, the same command on each with `--at NAME`, and in the list:

```json
"places": {
  "cards": {"does": ["prices", "make"], "options": {"all": "--device cuda:0,cuda:1,cuda:2,cuda:3"}},
  "desk":  {"does": ["judge"], "model": "/own/disk/model", "copy": "/own/disk/quants"}
}
```

## Price

At every place a word is drawn from the original's own chances, and what it sends back is caught on both sides of every matrix. From those two squares follows what any error of the matrix costs, in **nats of KL a place**: one unit for an expert, a query matrix and the head.

`prices` prints the kinds of matrices, dearest first, by nats for each GB that four bits save. **Leave alone** the top of that list, as far as the budget allows. Routers, head and table of words are kept by default.

Its last column says how many GB of each kind are **read for one word**. That bounds the speed of one chat; `make` prints the sum. An expert is read as seldom as it is chosen, the table of words never whole.

Know its limits:

- It is right for small errors. In our test on small random models it foretold the KL of a change within 15 percent on average, single matrices within a factor of two.
- Whole quants cost more than the sum: see the last column under [Measured](#measured).
- **It does not see an expert exchanged for another.** A changed router input can do that. The judge does see it.
- **A few places can rule a matrix.** `prices` shows the loudest ten. If 0.1 % of the places hold most of one, try `prices --most 0.1` with `make --damp-out 0.1`, and judge it beside the usual setting ([T37](trials.md)). At 30B the limit and three times the public text, rows still damped by 1, took 12 % off (T32); a limit of 0.001 brought nothing more that showed (T37).
- **It cannot choose between ways of rounding.** Squares flatter the rule that was fitted to them, up to four times ([F4](findings.md#findings)). Those of other texts can: [the gauge](#the-damping).

## Choose

`make --forms nvfp4,int8 --budget +3%`, or a number of bytes, gives each lot of matrices one form, or keeps it, so that all weights fit and the nats are fewest. Matrices that engines join (queries, keys and values; gate and up) are one lot with one matrix scale. For several cards or time limits put the prices into [allocate.py](fit.md#choose-together).

**How far?** On Qwen3-0.6B 3, 6 and 10 % more bytes took 24, 36 and 53 % off the KL ([T42](trials.md)): each step paid. Try them one after another, and stop where the engine is no longer faster than the best other, where the memory ends, or where the form that was ordered would hold less than half of the layers' weights.

## The head

It is read whole for every word, and most published quants leave it in 16 bits. MEASURED, Qwen3-0.6B, both sides, RTX 3090: with the head in INT8 one chat writes 6.8 % faster, and KL rises by 0.2 % ([T39](trials.md)). Try it in every list: `--head int8`, or `fp8`, `nvfp4`.

**In a model of experts all the rest is like a head:** read whole for every word. In Qwen4-35B-A3B a word reads 5.2 GB, only 0.57 of them experts. In 8 bits the rest adds about 4 % to the KL and takes 44 % off the bytes (T43, ESTIMATE). `--budget` spends there first: a byte saved there costs 20 to 160 times what it costs in an expert.

Many small models have no head of their own: the table of words serves as one. Then a rounded head makes the file larger, by 0.16 GB there, and the model faster all the same. Give it a head first, and take that copy as the original from then on, for pricing, rounding and judging:

```sh
$R untie --model $MODEL --out untied
```

## Round

A form with a scale for every small block leaves two choices: the scale, and where a rounding error goes.

| `--rule` | What it does |
|---|---|
| `plain` | The largest weight of a block sets its scale. Most published quants ([T38](trials.md)). |
| `searched` | Every scale that can win is tried; errors weigh by what the column reads. |
| `one` | Searched, and each error is made good by the columns still to come (GPTQ). |
| `both` | The same, and by the rows still to come, weighed by what the answers feel (YAQA). |

**Take `both`** ([YAQA](research.md#the-other-side-and-a-price-in-kl-yaqa), [T25](trials.md)). The rows' square is far less certain than the columns', so it is damped ten times more: 1 against 0.1. With 0.01 for the rows two sides were worse than one on Qwen3-0.6B. For the columns 0.01 is what most use, and where texts are few it learns them by heart: 0.1 was 6 % closer there, and farther nowhere that could be told ([T51](trials.md)).

### The damping

How much the squares are damped decides whether the second side pays, and how much is learnt by heart. `gauge` rounds four layers in eight ways and prices each way by a few texts from collections that the rounding never saw. **Never by other texts of the same collections: they ask for too much trust.** By them damping 1 looked 6.2 % farther on Qwen3-0.6B and was 3.5 % closer, the quarter 0.8 % farther and was 5.4 % closer. They may rank quants that were trusted alike. By texts of other collections the gauge agreed with the judge within 5 % on three models ([T33, T53](trials.md)). It keeps the usual setting unless another is foretold more than that much closer. **At 30B it finds what was worth most:** `--shrink 0.25 --damp 0.05`, a quarter off all that two columns seem to have in common, 16 % less KL (T51). In a list `"make": "gauged"` does it. By hand:

```sh
$R prices $M --texts aside.safetensors --few --out aside
$R gauge  $M --squares squares --other aside
```

One setting for the whole model: chosen matrix by matrix it gained nothing (T34).

**More texts later?** Take the squares of the new ones alone, into a folder of their own, and name both: `make --squares squares more`, and `gauge` likewise. They add up as if all texts had been read at once; their prices are averaged. So a long price run can also be cut into parts, or shared among machines. Two whole sets from different collections serve as each other's gauge first. **No room for two?** `$R prices $M --texts more.safetensors --out squares --onto`, with the same `--most` as before, adds the new ones into the files that lie there; broken off, the same command finishes it. Squares of other weights, taken with other settings or from texts that are in already are refused. Those of a 35B model of experts take 296 GB a set.

**Two ways the gauge cannot tell apart, on a large model:** round every fourth layer in both and keep the rest exact. The judge tells them apart for a quarter of the rounding: at 0.6B they lay 12 % apart so, 11 % as whole quants (T46).

```sh
$R make $M --squares squares --rule both --keep 'layers\.(?!(\d*[02468])?[048]\.|\d*[13579][26]\.)' --out fourth
```

### Measured

2026-12-29, one run each. KL in nats a place against the original, with borders of 95 % when whole texts are drawn anew. Matrices in NVFP4; head, table of words and routers kept; activations in full. Fit and judge texts are public and come from different collections.

**Qwen3-0.6B**, dense, one RTX 3090. Learnt from 113,000 places, judged on 121 texts, 122,000 places: prose, law, code and the model's own answers.

| Rule | KL | Same first word | Foretold KL |
|---|---|---|---|
| plain | 0.158 (0.149 to 0.168) | 82.8 % | 0.154 |
| searched | 0.093 (0.087 to 0.100) | 86.8 % | 0.079 |
| one side | 0.066 (0.061 to 0.072) | 89.0 % | 0.040 |
| **both sides** | **0.060** (0.055 to 0.067) | 89.8 % | 0.029 |
| spoiled | 0.174 (0.164 to 0.185) | 82.0 % | 0.166 |

**[tinymoe2m](run.md#trained-mixtral)**, a small trained Mixtral, on a processor. Learnt from 96 texts, 49,000 places, judged on 96 others: prose, law and code.

| Rule | KL | Same first word | Foretold KL |
|---|---|---|---|
| plain | 0.230 (0.219 to 0.241) | 68.9 % | 0.177 |
| searched | 0.164 (0.157 to 0.173) | 73.7 % | 0.117 |
| one side | 0.102 (0.095 to 0.110) | 79.4 % | 0.063 |
| **both sides** | **0.082** (0.076 to 0.088) | 81.7 % | 0.048 |
| spoiled | 0.253 (0.241 to 0.266) | 67.8 % | 0.193 |

The original against itself gave 0 on both, and the judge saw the spoiled quant: 10 % farther, 9 to 11.

- **The damping was chosen on the Qwen3 texts above.** On others that had no part in it, 32 learnt from and 32 judged, one side gave 0.054 and both sides 0.048 (0.043 to 0.053) (T28).
- **More text helps the second side.** With 407,000 places both sides came to 0.058 on Qwen3-0.6B; one side stayed at 0.066 (T24). As much came from 113,000 places of thirteen collections with the columns damped 0.1, as `fetch` and `make` do now (T51, T52).
- **MXFP4** on the same model: plain 0.235, both sides 0.122 (T26).
- **Two published NVFP4 quants** of Qwen3-0.6B, weights alone by this judge: 0.158 and 0.156. That is the plain rule (T23), as in six of seven (T38).
- **A budget of 0.900 GB** instead of 0.870 put 24 of 196 matrices in FP8 and gave 0.045 (0.040 to 0.050): a quarter less KL for 3 % more bytes (T27).

## Rare experts

An expert that few places reach has squares that mean little. `make` mixes in its layer's average expert, worth `--borrow` places (256). An expert with thousands of its own hardly notices. From 1,500 of its own up, 0 to 4,096 borrowed lay within 4 % of each other, in no order ([T54](trials.md)).

MEASURED on tinymoe2m, both sides, 256 borrowed against none:

| Places an expert had | KL |
|---|---|
| 2 to 128, in a layer known from 49,000 | 38 % less (36 to 39) |
| 115 to 1,477, in a layer known from 49,000 | 11 % less (8 to 13) |
| 115 to 1,477, the whole fit from 3 texts | 4 % less (2 to 6) |
| 426 to 5,892, the whole fit from 12 texts | no difference seen |
| 2 to 128, the whole fit from one text of 128 words | **11 % more** (9 to 13) |

So it helps where the layer is well known and the expert is not. It does not replace text.

## Publish

`checkpoint` writes the original with its matrices exchanged, and in `config.json` a declaration that weights are rounded and activations are not. Every tensor is read back. `--like PUBLISHED_QUANT` holds names, types and shapes against a quant of the same model that is known to load. A head that is only a copy of the table of words is left out, as published quants do.

| `--as` | Holds | Loaded so far (MEASURED, RTX 3090, vLLM 0.21) |
|---|---|---|
| `modelopt`, NVIDIA's | NVFP4, FP8 | NVFP4 yes: loss 2.180, by our judge 2.179. NVFP4 beside FP8 no: the card has no FP8 of its own |
| `compressed-tensors`, llm-compressor's | NVFP4, INT8 | NVFP4 beside INT8 and an INT8 head yes: loss 2.1998, by our judge 2.1996 |

- **FP8 needs a card that has it,** from compute capability 8.9 up. vLLM 0.36 reads it beside NVFP4 by its source, for dense layers only; we have not tried it.
- **MXFP4** is refused: we know no engine that reads a declaration of it with activations in full.

## Time and room

`rehearse` foretells them for your model and machine. What they are made of:

- **Disk:** 2 × (rows² + columns²) bytes a matrix for the squares. If others keep the drive busy, take another one for `work`, or memory (`/dev/shm`) where there is room. From a hard drive read them into memory first, in one stream: `cat work/squares/* > /dev/null`. MEASURED: 180 MB/s so, 63 for four programs that read at once.
- **Know what the drive does when its fast part is full.** A large NVMe drive then took 80 MB/s and later 25, a second for each request: a layer took 70 s in place of 21 (MEASURED). Squares of a large model go into memory or onto a drive that nobody else reads from.
- **Card:** one layer, twice that much for its squares, one batch. MEASURED: 2.4 GiB for Qwen3-0.6B.
- **Host:** what every layer reads, 4 bytes × places × width × layers. `--every 6` keeps a sixth and walks forward twice.
- **Rounding on a card:** [rounding.cu](../scripts/rounding.cu), compiled, by `--program`. MEASURED on an RTX 3090: all of Qwen3-0.6B in 42 s for both sides, 22 s for one.
- **When the list is closed** delete its `squares`, `aside`, `quants` and the judge's `original.safetensors`, after the public folder has been read back. The book, the figures and the logs stay; of our 17 GB they were 0.1.
- **Refused, loudly:** models whose layers share more than they hand on, weights in an unknown form, layers that are not in one list.
