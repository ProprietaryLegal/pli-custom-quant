# PLI Custom Quant

![PLI Custom Quant: make the model fit. An agent skill for Claude Code and Codex](docs/img/banner.png)

Give your agent a model and a machine. You get a smaller model that fits, made from the original weights, and an honest account of what it lost.

- **Fit this machine:** a byte budget with your longest chats already reserved, for cards, a DGX Spark or a Mac, and the forms your kernels read fastest.
- **Good at this work:** what every matrix costs you in quality on your own texts, so that the dear ones keep their bits.

It works on any causal Transformers model, mixtures of experts included, one layer in memory at a time. On Qwen3-0.6B its NVFP4 loses **62 % less** than the usual rounding, in the same bytes and the same published form:

| Rounding, all in NVFP4 | Distance from the original (KL) | Same first word |
|---|---|---|
| Usual: the largest weight sets the scale | 0.158 | 82.8 % |
| Scales searched | 0.093 | 86.8 % |
| Errors passed on, one side | 0.066 | 89.0 % |
| **Errors passed on, both sides** | **0.060** | **89.8 %** |

MEASURED 2026-12-29 on one RTX 3090, one run each, 121 public texts. [Borders, and a mixture of experts](skills/pli-custom-quant/references/prices.md#measured).

## Install

Bash and Python 3.10 or later. The skill serves **Claude Code and Codex**.

```sh
git clone https://github.com/ProprietaryLegal/pli-custom-quant
cd pli-custom-quant
python3 -m pip install -r requirements.txt          # budget, packs and scoring
python3 -m pip install -r requirements-models.txt   # Transformers models too (Python 3.11)
./install.sh --both                                 # or --claude, --codex
./check.sh                                          # no card and no network needed
```

Start a fresh session, invoke `/pli-custom-quant` or `$pli-custom-quant` and say what you want:

> Fit this model on my cards. Keep room for my longest chats and the drafter. Show me which formats you measured, what you kept, what got worse and what remains untested. Keep my examples and the pack local.

The installer honors `CLAUDE_CONFIG_DIR` and `CODEX_HOME` and refuses to overwrite local edits. To update, pull and install again. Everything runs on your machine; no model and no private text comes with the skill.

## What is in it

| Start here | What you get |
|---|---|
| [Skill](skills/pli-custom-quant/SKILL.md) | The steps for each of the two jobs, and when to stop |
| [Others](skills/pli-custom-quant/references/others.md) | What has been made of this model already |
| [Measure](skills/pli-custom-quant/references/machine.md) | Budget of cards or shared memory, kernel times, handoff to [Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder) |
| [Price and round](skills/pli-custom-quant/references/prices.md) | The cost of every matrix, NVFP4 and MXFP4 with searched scales, a checkpoint others can load |
| [Choose](skills/pli-custom-quant/references/fit.md) | Texts, routing, mixed widths |
| [Other forms](skills/pli-custom-quant/references/formats.md) | EXL3, GGUF, 2 to 9 bits, large checkpoints |
| [Prove](skills/pli-custom-quant/references/proof.md) | A judge that has been tried, then real answers and speed |
| [Research](skills/pli-custom-quant/references/research.md) | The papers behind each choice, and what came of them here |
| [Decide](skills/pli-custom-quant/references/lessons.md) | What went wrong before and what to try next |
| [Working on the skill](AGENTS.md) | Map, commands and rules of this repository |

[A whole run in one minute](skills/pli-custom-quant/references/run.md) needs no model. [One whole build](skills/pli-custom-quant/references/eight-card.md) is PLI Labs' DeepSeek on eight cards. This skill makes weights; speed needs a kernel that reads them.

[Apache-2.0](LICENSE) covers our code. See [credits and separate upstream terms](CREDITS.md).
