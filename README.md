# PLI Custom Quant

![PLI Custom Quant: make the model fit. An agent skill for Claude Code and Codex](docs/img/banner.png)

Give your agent a model and a machine. You get a smaller model that fits, made from the original weights, and an honest account of what it lost.

- **Fit this machine:** a byte budget with your longest chats already reserved, for cards, a DGX Spark or a Mac, and the forms your kernels read fastest.
- **Good at this work:** what every matrix costs you in quality on your own texts, so that the dear ones keep their bits.
- **From one list:** name the quants you want and what you expect of each. The first layers go through every step in minutes, and tell what fails and how long the rest takes. Then all are made, judged and compared, on one machine or several, and the book is written for you.

It works on causal Transformers models, mixtures of experts included, one layer in memory at a time, and [says at once](skills/pli-custom-quant/references/prices.md#time-and-room) when it cannot. On Qwen3-0.6B its NVFP4 loses **62 % less** than the usual rounding, in the same bytes and the same published form, and 41 % less than the best other we found:

| Rounding, all in NVFP4 | Distance from the original (KL) | Same first word |
|---|---|---|
| Usual: the largest weight sets the scale | 0.158 | 82.8 % |
| Scales searched | 0.093 | 86.8 % |
| Errors passed on, one side | 0.066 | 89.0 % |
| **Errors passed on, both sides** | **0.060** | **89.8 %** |
| The same, head and dearest matrices in INT8 | 0.047 | 90.7 % |
| [The best other](https://huggingface.co/Xylolabs/Qwen3-0.6B-NVFP4), December 2026 | 0.102 | 86.5 % |

MEASURED 2026-12-29 on one RTX 3090, one run each, 121 texts, 25 of them the model's own answers. [Borders, and a mixture of experts](skills/pli-custom-quant/references/prices.md#measured).

On a model of 30B the same way came **32 % closer than the maker's own retrained quant**, on public text and on the model's own answers ([T55](skills/pli-custom-quant/references/trials.md)), and in a 35B mixture of experts **14 % closer than the better of the two published NVFP4 files we judged** in December 2026 ([T61](skills/pli-custom-quant/references/trials.md)). With its head in INT8 and 10 % more bytes for the dearest matrices the small one came 70 % closer than the best other and wrote 7 % faster in vLLM, from a larger file, 0.80 GB for 0.56 ([T42](skills/pli-custom-quant/references/trials.md)).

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

**V100 or older:** PyTorch's newer builds for CUDA 12.8 and up leave these cards out. Our V100 run on `torch==2.10.0` from `https://download.pytorch.org/whl/cu128`; newer versions, and older cards, need the builds from `.../whl/cu126`. All with the `nvcc` of CUDA 12.

Start a fresh session, invoke `/pli-custom-quant` or `$pli-custom-quant` and say what you want. One sentence is enough:

> Build our own NVFP4 quant of this model, better than the maker's, for vLLM on my two cards.

> Make this model fit on my cards. Keep room for my longest chats and the drafter, and my examples on this machine.

The installer honors `CLAUDE_CONFIG_DIR` and `CODEX_HOME` and refuses to overwrite local edits. To update, pull and install again. Everything runs on your machine; no model and no private text comes with the skill.

## What is in it

| Start here | What you get |
|---|---|
| [Skill](skills/pli-custom-quant/SKILL.md) | How an order is read, the run step by step, what settles each choice |
| [Others](skills/pli-custom-quant/references/others.md) | What has been made of this model already |
| [Measure](skills/pli-custom-quant/references/machine.md) | Budget of cards or shared memory, kernel times, handoff to [Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder) |
| [Price, round, judge](skills/pli-custom-quant/references/prices.md) | All commands of a run, the list, the cost of every matrix, a checkpoint others can load |
| [Choose](skills/pli-custom-quant/references/fit.md) | Texts, routing, mixed widths |
| [Other forms](skills/pli-custom-quant/references/formats.md) | EXL3, GGUF, 2 to 9 bits, large checkpoints |
| [Prove](skills/pli-custom-quant/references/proof.md) | What decides, a judge that has been tried, then real answers and speed |
| [Trials](skills/pli-custom-quant/references/trials.md), [findings](skills/pli-custom-quant/references/findings.md) | Every trial with its forecast and result, and what holds |
| [Research](skills/pli-custom-quant/references/research.md) | The papers behind each choice, and what came of them here |
| [Decide](skills/pli-custom-quant/references/lessons.md) | What went wrong before and what to try next |
| [Working on the skill](AGENTS.md) | Map, commands and rules of this repository |

[Packs of 2 to 9 bits](skills/pli-custom-quant/references/run.md) need no card, and their exercise no model. [One whole build](skills/pli-custom-quant/references/eight-card.md) is PLI Labs' DeepSeek on eight cards. This skill makes weights; speed needs a kernel that reads them.

[Apache-2.0](LICENSE) covers our code. See [credits and separate upstream terms](CREDITS.md).
