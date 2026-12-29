---
name: pli-custom-quant
description: "Fit and verify a custom quantization for a model, machine and workload. Use for models that do not fit, mixture-of-experts routing and promotion, NVFP4 or MXFP4 made from the original weights, which matrices to leave alone, dense rounding, mixed bit widths, calibration, packing, existing quants of a model, or quality and speed checks. Hand kernel work to pli-volta-builder."
---

# PLI Custom Quant

Deliver a pack that loads, its byte budget and evidence of what changed. Lead with what fits, the speeds and the quality cost by kind of work. Call a missing check **inconclusive**. Keep measured, reported and estimated figures apart.

**Fit** asks for speed and room on one machine: start from its memory, its links and the forms its kernels read. **Good** asks for the best answers at one kind of work: start from its texts. Ask which one it is, take the steps in order and read only that column. Many builds need both: fit first, then spend what is left on good.

**First** read [what the trials say](references/findings.md). **Before each run** write the figure you expect. **Last** add your trials to [the record](references/trials.md) and correct every rule they contradict.

| Step | Fit: fast, on this machine | Good: right, at this work |
|---|---|---|
| 1. Others | [What have others made of it?](references/others.md) Take the forms and speeds. | The same page. Take their closeness, by one judge. |
| 2. Start | [Inventory and budget](references/machine.md), chats and drafter reserved, [shared memory](references/machine.md#memory-that-is-not-a-cards-own) and tables included. Time the kernels with `bench`. | [Texts](references/fit.md) by kind and share, whole sources split. The model's own answers in chat form belong in them. |
| 3. Price | [Nats a matrix, in every form its kernels read](references/prices.md), beside bytes and time. | The same prices from your own texts. They say what to leave alone. |
| 4. Choose | `make --budget` for one memory, [allocate.py](references/fit.md#choose-together) for several cards and times. | More bits for the dearest, 3 % more bytes first ([F5](references/findings.md#findings)), until step 6 is met. |
| 5. Round | [Search the scales, pass errors on](references/prices.md#round). [Other forms](references/formats.md): EXL3, GGUF, 2 to 9 bits. | The same, both sides of the matrix. |
| 6. Prove | Load it, fill every chat, time the server. Then closeness on public texts. | [Rule first](references/proof.md), a judge that has been tried, fresh texts by kind, then blind answers. |
| 7. Release | [Card](templates/model-card.md), licences, a rehearsal as a new user. | The same. |

**Stop** when a reserve is negative, a form has no working reader, a text's rights are unknown, the judge does not see a spoiled quant, or a rule fails. [What to do then](references/lessons.md).

**Tools.** `scripts/requant.py` works on any causal model of Transformers, one layer in memory at a time: `others`, `texts`, `prices`, `make`, `judge`, `checkpoint`. `scripts/quant.py` builds a [portable CPU pack](references/run.md) of 2 to 9 bits, live or from [layer captures](references/formats.md). `scripts/machine.py` measures and budgets. Kernels: [pli-volta-builder](https://github.com/ProprietaryLegal/pli-volta-builder), phase 7.

**Before you begin** fill [the plan](templates/plan.md) outside the repository: model revision, devices, context, chats, the rule. The owner decides on hardware, interruptions, money and publication. Prompts, routes, rows and prices from private texts stay local. One writer for each output; [prompts for helpers](templates/briefs.md); [one whole build](references/eight-card.md).
