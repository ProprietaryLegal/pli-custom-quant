---
name: pli-custom-quant
description: "Make our own quant of a model, closer to the original and faster than what exists: requantize from the original weights (NVFP4, MXFP4, FP8, INT8, EXL3, 2 to 9 bits), fit it to a machine, an engine or a kind of work, prove it, publish it. Use for 'quant', 'requant', 'quantize', 'better than the maker's NVFP4', 'make it fit', which matrices to leave alone, experts and their routing, calibration texts, comparing the quants of a model, or checking their quality and speed. Hand kernel work to pli-volta-builder."
---

# PLI Custom Quant

From one sentence, "our own quant of this model, better and faster", to a checkpoint that loads, with figures that show what it gained and what it lost. Lead with those. Call a missing check **inconclusive**. Keep measured, reported and estimated figures apart.

## Read the order

It is short. Settle the rest yourself, write it into [the plan](templates/plan.md), say in under a hundred words what comes first, and begin.

| Said | Means |
|---|---|
| "our own", "better" | Closer to the original than the best quant there is, the maker's included: by one judge, on public texts **and** on the model's own answers, borders clear of zero. In no more bytes, or say how many more and what they buy. **"The closest"** only when every published quant of the form that claims to be close went [through the same judge](references/proof.md#what-decides). |
| "NVFP4" | The form of more than half of the layers' weights; `make` prints the share. Head and dearest matrices may stand in 8 bits; the name and the card say so. |
| "4-bit", no form named | The form that an engine reads on those very cards today; settle it before the download. For V100 and older [Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder) names the engines. |
| "faster" | Fewer bytes read for each word: [the head first](references/prices.md#the-head), and in a model of experts all that is not an expert. Or a form the kernels read faster. Timed on the engine beside the best other: one chat and sixteen, and with no use named neither may lose. How well the values are rounded changes no speed. |
| "for our engine" | [A form its loader reads](references/prices.md#publish) on that very card, today. Any other is [priced](references/formats.md) before someone writes a reader. |
| "as much as fits in full precision" | Eight bits for what counts least and 16 for the rest, before any NVFP4: at 30B that was eighteen times closer in fewer bytes ([T60](references/trials.md)). |
| "make it fit", "for these cards" | [Budget](references/machine.md) first, the longest chats and the drafter reserved. |
| "good at my work" | [Texts](references/fit.md) of that work. They stay on the owner's machine. |
| "use X if needed" | Do without it first. If it is needed, say what stops there and for how long. |
| "publish it" | If it is better. If not, say so, and what you would try next. The account and the brand are the owner's: if the order names none, leave them open in the card. |
| "how far is it?" | `trials LIST --show`, then two sentences: what is measured, what comes next and when. |

Ask only before you spend money, stop programs of others, or publish what nobody ordered to publish.

## The run

`S` is this skill's folder, `R="python3 $S/scripts/requant.py"`; each word says what it does with `--help`. Work in a folder of your own, never in the skill's. [All commands in one piece](references/prices.md#the-commands).

| | Do | With |
|---|---|---|
| 1 | **Look.** What others have made of the model, whether they retrained it, and which of them did better than plain rounding. What the engine reads. Which cards, memory and disk are free. | [`others`](references/others.md), [machine](references/machine.md) |
| 2 | **Fetch** the original to the machine's own disk, in the background. **Meanwhile the first list on a small model,** `Qwen/Qwen3-0.6B`: it tries every tool on this machine, and questions about rules are answered there, two minutes a trial. A model under 2 GB is its own small model. | [trials.json](templates/trials.json) |
| 3 | **Texts:** one set to learn from, one to judge by, a few for the gauge, each from collections of its own, or the tools stop; the original's own answers in the first two. | [`texts`](references/fit.md#texts-for-requantpy) |
| 4 | **List** the quants worth making and the best of others, each with the change you expect. | [the list](references/prices.md#the-list) |
| 5 | **Rehearse,** from 2 GB up: the first layers go through every step. It names what fails, and foretells time, memory and disk. | `rehearse` |
| 6 | **Run the list:** prices, damping, rounding, judge, one after another, on one machine or several. | `trials` |
| 7 | **Decide** by the judge on new texts, never by a forecast or by texts it learnt from. | [What decides](references/proof.md#what-decides) |
| 8 | **Deliver:** write it as others can load it, start it in the engine, see that it reads what was judged, time it beside the best other. | `checkpoint`, [`engine`](references/proof.md#then-the-engine) |
| 9 | **Publish** with its [card](templates/model-card.md), then start it from the card alone, as a stranger would. | |
| 10 | **Learn, then clear up:** what is new goes into [the record](references/trials.md), and rules it contradicts are changed. Your own [squares, trial quants and copies](references/prices.md#time-and-room) go, unasked. | |

## What settles a choice

[What the trials say](references/findings.md), and how surely. Read it before step 4.

| Choice | What we do | Rests on |
|---|---|---|
| Bits, where | More for the dearest matrices, by your own prices: 3 % more bytes first, then 6, while the engine is no slower | [RCO](references/research.md#bits-where-they-pay-rco), [T27, T42](references/trials.md) |
| Head, and all beside the experts | INT8 or FP8, not 16 bits | T39, T43 |
| Scale | Searched by what the column reads | [H-Scale](references/research.md#scales-by-what-the-column-reads-h-scale), T10, T11 |
| Rounding | Errors passed on, in one pass | [GPTQ](references/research.md#errors-passed-on-gptq), T10, T23, T35 |
| One side or both | Both, columns damped by 0.1 and rows by 1, unless `gauge` finds another clearly better | [YAQA](references/research.md#the-other-side-and-a-price-in-kl-yaqa), T25, T28, T32, T51 |
| **Few texts are learnt by heart** | The book shows it beside the KL on new texts. From 2 up trust them less, as far as `gauge` says: worth 16 % at 30B, 10 % in a 35B model of experts, and it costs nothing | [KLDQ v4](references/research.md#against-learning-by-heart-kldq-v4), T50 to T55 |
| How much text | Then this: [35 places](references/fit.md#texts-for-requantpy) for each column of the widest matrix, in a model of experts of what one expert reads; a quarter of them the model's own words. Twice as much brought a 30B 5 % and a 35B model of experts 3 %, trusted no more than before | T24, T31, T32, T41, T54, T56, T61 |
| Norms | Left alone; tuned after both sides they gave 0.6 % | [Norm Tweaking](references/research.md#norms), T44 |
| Rare experts | Borrow from a layer that is well known | [FEED](references/research.md#rare-experts-feed) goes another way, T22 |
| Drafter | Trained on the original, tested on the quant | [Speculators](references/research.md#drafters), no trial of ours |
| Judging | Tried first; KL, first word and loss; own answers. School sums for the reader | [Nikolić](references/research.md#the-judge), T13, T14, T20, T45 |

**Stop** when a reserve is negative, a form has no working reader, a text's rights are unknown, or the judge does not see a spoiled quant. [What to do then](references/lessons.md).

## Other work

- **Several cards of unlike room, or time limits:** [allocate.py](references/fit.md#choose-together).
- **EXL3, GGUF, 2 to 9 bits:** [other forms](references/formats.md), [packs without a card](references/run.md).
- **Kernels:** [pli-volta-builder](https://github.com/ProprietaryLegal/pli-volta-builder), phase 7.
- **Helpers:** [prompts](templates/briefs.md), one writer for each output. [One whole build](references/eight-card.md).
