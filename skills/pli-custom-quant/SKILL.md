---
name: pli-custom-quant
description: "Fit and verify a custom quantization for a model, machine and workload. Use for models that do not fit, mixture-of-experts routing and promotion, dense rounding, mixed bit widths, calibration, packing or quality and speed checks. Hand kernel work to pli-volta-builder."
---

# PLI Custom Quant

Deliver a loadable pack, its byte budget and evidence of what changed. Lead with what fits, the speeds and the quality cost by kind of work. Call a missing check **inconclusive**. Separate a projection, a part measured alone and a result from a running server.

Start in this skill directory. Keep the working folder outside the repository. Use an existing plan if present. Confirm the model revision, target devices, context and concurrency before fitting. Put unresolved facts and the next measurement in [the plan](templates/plan.md). The owner controls hardware, interruptions, spending and publication. Keep prompts, routes, rows, token data and per-expert decisions local.

**For a small public model**, follow [the runnable recipe](references/run.md). If only a nominal card size is known, keep the original as a control and state assumed reserves. A compression request can still produce a measured CPU pack. [Register before scoring](references/run.md#register-a-decision-before-scoring) for a verdict. For multiple cards or a model that exceeds memory, start at the relevant row below. Use [the decision table](references/lessons.md) when a check fails and [the eight-card example](references/eight-card.md) for a complete historical decision.

| Step | Action and evidence | Stop or change course when |
|---|---|---|
| 1. Machine | [Inventory](references/machine.md) with `scripts/machine.py`. Record usable memory, bandwidth, links, RAM, drive and working readers. | A key measurement is unknown. Mark the gap and work on the processor. |
| 2. Budget | Fill [measurements.json](templates/measurements.json) for each rank, including cache, drafter and overhead. Run `budget`. | Any rank or critical stage exceeds its limit. Recut or shrink. |
| 3. Speed | Use `bench` at real decode and prompt shapes. Hand missing or slow kernels to [pli-volta-builder](https://github.com/ProprietaryLegal/pli-volta-builder), phase 7. | Wrong output, a noisy comparison or a broken variant that passes. |
| 4. Texts | [Split whole documents](references/fit.md) by source and kind. Run `scripts/calibrate.py --check`. Freeze rules and the final panel. | Unknown rights, duplicates, source leakage or exposure of private text. |
| 5. Routes | Use [adapters](scripts/adapters.py) to capture actual inputs, chosen experts and applied weights. Check totals by layer, phase and kind. | Missing, padded, duplicated or unrepresentative rows. |
| 6. Error | [Fit and choose](references/fit.md) with `layer.py` and `allocate.py`. Price dense projections separately. | No judge evidence, infeasible costs or unstable choices on more data. |
| 7. Pack | [Encode](references/formats.md) for a real reader. Verify source identity, bytes, indices, checksums and reload. | A stale record, missing shard, wrong shape or unproved conversion. |
| 8. Prove | [Register and score](references/proof.md) against the reference and its repeat by kind, then judge answers and time the server. | Any preregistered rule fails or stays inconclusive. Preserve the result. |
| 9. Release | [Prepare the card](templates/model-card.md), check the licence chain and audit the release allowlist. Rehearse as a new user. | No release authorization, incomplete terms, private artifacts or unreproduced results. |

Use [these prompts](templates/briefs.md) for the next step or for independent helpers. Keep one writer per output. After a restart, compare the frozen inputs and recorded checksums before resuming. A smaller file alone cannot establish that more chats fit.
