# For whoever works in this repository

PLI Custom Quant is a skill for Claude Code and Codex: it makes a model smaller from its original weights, to fit a machine or to be good at one kind of work, and says what was lost. This repository is its only source. Edit here, never in an installed copy.

## Read first

1. [SKILL.md](skills/pli-custom-quant/SKILL.md): the steps, and what settles each choice.
2. [findings.md](skills/pli-custom-quant/references/findings.md): what holds, how surely, and what is open.
3. [trials.md](skills/pli-custom-quant/references/trials.md): every trial with its number, forecast and result.
4. [research.md](skills/pli-custom-quant/references/research.md): the papers, ordered by what they change.

## Map

| Where | What |
|---|---|
| `skills/pli-custom-quant/` | All that is installed. Nothing outside it reaches a user's agent. |
| `SKILL.md` there | One screen that sends the reader on. It explains nothing twice. |
| `references/` | One page a step. Change a page before you add one. |
| `scripts/requant.py` | Any Transformers model. `others`, `texts`, `prices`, `make`, `judge`, `checkpoint` and `engine` each do one thing; `gauge` finds the damping, `trials` runs a list of quants through them, `rehearse` does so with the first layers, `untie` gives a model a head of its own. Each word is a file; `walk.py`, `fourbit.py`, `rounding.py`, `rounding.cu` and `several.py` serve them. |
| `scripts/quant.py`, `machine.py`, `quality.py` | Portable packs of 2 to 9 bits, budget and kernel times, scoring. |
| `templates/`, `tests/` | Forms to fill in; `run_all.sh` and `test_requant.py`. |

## Commands

```sh
python3 -m pip install -r requirements-models.txt    # requirements.txt alone leaves the tests of requant.py out, and says so
./check.sh                                           # everything, on a processor, no network, seven minutes
./check.sh --mixtral MODEL_FOLDER                    # and the small trained Mixtral
python3 skills/pli-custom-quant/tests/test_requant.py Rounding
./install.sh --self-test
```

`ROUNDING_SO=/path/rounding.so` adds the tests of the card program; its head says how to compile it. With `REQUANT_CARD=cuda:0` beside it the whole way runs on that card, by two processes. Do that after every change to `prices`, `gauge`, `make`, `judge` or `several`: half precision and shared cards show faults that a processor never does.

## Rules

- **Every figure** is MEASURED (hardware, date, texts, runs), UPSTREAM (whose, under which conditions) or an ESTIMATE (with its arithmetic). Nothing else.
- **Every instruction** in the skill names the trial or the paper it rests on. One that has neither says so.
- **A new method enters by a trial** against today's best, on a model of its own. Write the figure you expect before the run. A result that contradicts a rule changes the rule the same day. Numbers of trials never change.
- **A judge first shows that it sees:** the original against itself gives 0, and a quant spoiled on purpose fails. Settings are chosen by the judge, or by texts of other collections; never by what the quant learnt from, for it knows that by heart.
- **Tests** take their expected values from outside the code: a definition, every way tried, a changed model. Never weaken one to pass.
- **Fail at once.** No retry, no fallback. "Could not look" is not "found nothing".
- **The repository is public.** No private text or model, no name of a machine, person, client or folder of ours, no serial number, no credential.
- **No line credits an AI,** in a page or a commit. Commits are by PLI Labs, small, one matter each.
- **Others' work** stands in [CREDITS.md](CREDITS.md) in the same commit. No text or code whose licence forbids it, no PDF: addresses only.
- **Short, plain English,** the answer first.

## A new version

1. `./check.sh` passes, and someone who did not build the change has read it.
2. It is merged into `main` and pushed, on the owner's word.
3. On each machine: `git pull`, `./install.sh --both`, `./install.sh --check`. The installer refuses to overwrite an edited copy: bring the edit here first.
4. Start a fresh session. A running one keeps the old text.
