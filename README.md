# PLI Custom Quant

![PLI Custom Quant: make the model fit. An agent skill for Claude Code and Codex](docs/img/banner.png)

Make a model fit the machine you have. Start with memory left after the longest chats, measure the cost of smaller weights on your own work, then spend each card’s remaining bytes where they protect the most quality.

This is one skill for **Claude Code and Codex**. It grew out of PLI Labs’ [eight-card DeepSeek build](skills/pli-custom-quant/references/eight-card.md). It covers routed experts and dense matrices. The scripts run locally. No model or private calibration data comes with the skill.

## Install

Use Bash and Python 3.10 or later for the core tools. Use Python 3.11 or later for the optional trained Mixtral example. In an environment for this project, run

```sh
git clone https://github.com/ProprietaryLegal/pli-custom-quant
cd pli-custom-quant
python3 -m pip install -r requirements.txt
./install.sh --both
./install.sh --check
./check.sh
```

Use `--claude` or `--codex` for one copy. The installer respects `CLAUDE_CONFIG_DIR` and `CODEX_HOME`, otherwise using `~/.claude/skills` and `~/.codex/skills`. It refuses local edits. Reinstall from an updated clone to update an unchanged copy. Start a fresh session and invoke `/pli-custom-quant` or `$pli-custom-quant`.

> Fit this model on my cards. Keep room for my longest chats and the drafter. Show me which formats you measured, what you kept, what got worse and what remains untested. Keep my examples and the pack local.

## See a whole run

```sh
cd skills/pli-custom-quant
RUN=$(mktemp -d)
python3 scripts/quant.py run toy "$RUN" --bits 3,4,5,8 --budget 26000
python3 scripts/quant.py verify "$RUN/pack"
cat "$RUN/report.json"
```

The toy budget is a test case in bytes. The command fits on public excerpts, chooses widths on separate documents, checks every record, then runs the original, its repeat and the decoded pack on untouched texts. `./check.sh` from the clone also exercises a dense model, a restart, a corrupt record and an impossible budget. No GPU or network is needed after dependencies are installed.

**For a trained model**, use [the live Mixtral recipe](skills/pli-custom-quant/references/run.md), including the small public checkpoint and CPU instructions. Run `./check.sh --mixtral /path/to/hf` with that local checkpoint and the optional dependencies to repeat the trained-model checks. The reference codec writes real compressed expert or dense records. For scoring it expands them into the original model in RAM. The [standalone Mixtral bundle](skills/pli-custom-quant/references/run.md#make-a-standalone-copy) can be expanded without retaining the base checkpoint. Packed weight bytes exclude runtime allocations. A serving kernel and full load test are required for a card speed or fit claim.

| Start here | What you get |
|---|---|
| [Skill](skills/pli-custom-quant/SKILL.md) | The steps, commands, prompts and stopping conditions |
| [Measure](skills/pli-custom-quant/references/machine.md) | Per-card budget, checked timing and [Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder) handoff |
| [Calibrate and choose](skills/pli-custom-quant/references/fit.md) | Text splits, routing, error, mixed widths and dense rounding |
| [Encode](skills/pli-custom-quant/references/formats.md) | Adapters, large checkpoints, EXL3, GGUF, original weights and restart |
| [Prove](skills/pli-custom-quant/references/proof.md) | Paired quality intervals, actual answers and speed |
| [Decide](skills/pli-custom-quant/references/lessons.md) | What went wrong in earlier builds and what to try next |

[Apache-2.0](LICENSE) covers our code. See [credits and separate upstream terms](CREDITS.md).
