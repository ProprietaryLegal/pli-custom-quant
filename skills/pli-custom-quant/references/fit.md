# Measure use and spend the bytes

## Texts for requant.py

`texts fetch` brings public texts of prose, law and code, 32 of each for each split (`--each`), and 96 questions for the model to answer, from sources whose licence allows it. An answer ends after 512 words at most (`answers --length`); they fill the rows of a set one after another. [The commands](prices.md#the-commands) make of them:

| Set | From | What for |
|---|---|---|
| `fit` | its own sources, with the model's answers to its prompts | what the rounding learns from |
| `aside` | twelve texts, sources of their own | [the gauge](prices.md#the-damping): how far `fit` may be trusted |
| `test` | other sources, other prompts | the judge |

- **How much to learn from goes by the width:** 35 places for each column of the widest matrix ([F8](findings.md#findings)). Up to 3,000 wide 110 texts of 1,024 words do. A 30B model 20,000 wide wants 700,000 places (ESTIMATE): `fetch --each 100 --characters 12000`, `rows --length 2048`. In a model of experts count what one expert reads: 35 × its columns × experts ÷ experts a word ([T54](trials.md)). `rehearse` and `prices` say what a column gets. To judge, 110 texts do at any size.
- **Does it know them by heart?** `trials` judges every quant on 16 of the texts it learnt from as well. What it leaves of plain's KL on new texts, over what it leaves there, stands in the book: 1 is nothing, 1.5 usual, and **from 2 up they are trusted too much** ([T50, T52](trials.md)). By hand: `--learnt fit.safetensors` with every `judge`.
- **Against it, first less trust:** `make --shrink 0.25 --damp 0.05` in place of damping 0.1. That took 16 % off at 30B, 10 % in a 35B model of experts, and cost 5 % on a small one (T51, T54): a `gauged` quant finds out. **Then more text:** three to four times as much brought small models 2 to 11 %, twice as much a 30B 5 % and a 35B model of experts 3 % (T61); trusted more again, nothing (T56). Only the new texts need [squares](prices.md#the-damping).
- **A quarter of the places in the model's own words,** in both sets, counted only where it speaks: so `fetch` brings three times as many questions as texts of a kind. Raised from a tenth to three tenths of `fit`, they brought its own answers 11 % closer and code 5 % farther, all together level (T41). Four times the public text alone made its own answers 6 % worse (T24).
- **For work of one kind** write `documents.jsonl` yourself, a line a text: `{"split", "kind", "source", "text"}`, and `"prompt": true` for a question to the model, with a kind of its own. `source` is the collection, then `#` and a number. One collection, one split: where two sets share one, the tools stop.
- **A model too large for one card** answers from the server that runs it: `texts answers --server`. If only a quant of it runs there, its words do for learning (T56) and for KL, not for the loss on the real next word (T59).

What follows is for traces of a running system: routing, experts, packs of `quant.py`.

## Make three sets before reading any scores

Write down the decisions in [the plan](../templates/plan.md). Count real tasks by kind, length, time reading and time writing. A long document should dominate only if the task calls for it. Give rare costly mistakes their own guardrail. A document cap controls storage and prevents one source from drowning out the others. Include realistic prefixes, generated continuations, structured tool output and long-context tasks when used. Preserve the deployment tokenizer, template, special markers, truncation policy and sampling mode.

* **Fit** learns rounding, input statistics and per-expert scales.
* **Judge** estimates costs of proposed forms, tuning and selecting widths. That makes it selection data.
* **Test** stays sealed until the pack, runtime and rule are frozen. Include new sources and at least one transfer kind if you claim transfer. Once used to change a decision, replace the panel for the next confirmatory test.

Keep related excerpts, translations, threads and near duplicates on one side. Split chronologically when the workload drifts. Use a stable source identifier, one JSON object per text in an array as in [public.json](../templates/public.json). Those short public-domain excerpts illustrate the interface. Orthography, punctuation and line breaks have been normalized. For a real run record edition, licence, digest and selection policy locally. Exclude sources that forbid the use. Keep your own work’s prompts and derived outputs on your own machine.

```sh
python3 scripts/calibrate.py --check templates/public.json
python3 scripts/quant.py run toy "$RUN/local" --texts "$RUN/documents.json" \
  --shares '{"prose":3,"verse":1}' --bits 3,4,5,8 --budget 26000 --save-rows
```

Here the illustrative shares are three quarters and one quarter. Supply all fitting kinds. Omission means equal shares. The check catches repeated normalized text, a source spanning splits, suspicious paths, credentials and contact patterns. It cannot tell whether a name, story or file is private. Inspect all text against an approved source list before sharing. A local-only run can specify `--private` for owner-approved data. That switch bypasses only the pattern check. Keep those directories out of version control, cloud services and third-party scoring. Use different output directories for each job.

## Capture after the router has made its decision

A row is the actual vector delivered to an expert. Capture it after the model’s normalization. Keep the selected indices **and the weights used in the final sum**, after corrections, renormalization and scaling. A bias used only for choosing the experts is different from a weight used in the sum. Save no padded or dropped rows. Count once per tensor-parallel group. For the fixed-top-k adapters each layer needs exactly `live rows × top-k` picks. Verify weight sums against the model’s rule. Reconstruct the weighted sum on sampled rows against the original block, separately checking the shared expert and residual. Compare prefill and decode independently. Separate accepted tokens from draft and verification work.

The live [Mixtral adapter](../scripts/adapters.py) hooks the actual experts. `--save-rows` writes arrays per layer, kind and split. The reference exercise uses teacher-forced input only. A deployment needs traces at its actual row counts and cache states. Count frequency, total weight and squared weight by kind, layer and expert. A busy expert with a small weight can matter less than an infrequent one with large outputs. If using a proxy engine, feed identical sequences through both and compare selected sets, weights and layerwise rankings. Recollect when the mismatch changes a choice.

**Enough rows** means the decision holds on more data. Record judge hits and effective sample size `(Σg²)² / Σg⁴` where g is a route weight. Refit on independent halves, then increase the data. Compare harm ranks, selected bytes changing hands, interval widths and the worst kind against limits set in advance. Bootstrap documents to keep correlated positions together. Inspect sparse layer/kind cells separately. No positive fit or judge routes overall stops the reference run. A zero-hit kind contributes zero to the observed sum but leaves its conditional error unknown. Collect more or lock that unit at original precision. Never infer safety from an empty cell. When you add text, keep the share of texts like the work, above all the model's own answers: four times the public text alone made those worse ([F8](findings.md#findings)).

## Fit, then price a form

For kind k with share s and n rows, give each row background weight s/n. For expert e let g be its applied route weight, zero on a miss. Normalize `(s/n) g²` across all rows of this expert, mix that with the background and compute `Xᵀ diag(weight) X`. The starting routed fraction 0.25 and damping 0.3 come from the [eight-card fit](eight-card.md). Validate them afresh. Gate and up share the input. Down needs its own Gram from the real gated hidden values. Never recover these by dividing by a small gate.

For an input row x, run all three matrices through the real nonlinearity and clip. Read a proposed record back before measuring. Per kind, estimate

```text
loss(e, form, k) = Σrows g² ||expert_form(x) − expert_original(x)||² / n
harm(e, form)    = Σk s[k] loss(e, form, k)
```

This prices use exactly once. A relative squared-error diagnostic divides the numerator by weighted reference output energy, with zero energy inconclusive. Avoid multiplying the absolute score by frequency a second time. The sum of expert harms ignores cancellation and later routing changes. Re-run whole layers and the whole model.

This error is in the expert's own units: it ranks the experts of one layer, never an expert against an attention matrix. For unlike matrices or distant layers take [prices in nats](prices.md): one pass forward and one back give every matrix a cost in the model's own currency.

**Dense models** use all rows with weight one. Capture each attention or feed-forward projection at its own input. Undo any fusion consistently. Price Q, K, V, output and the feed-forward projections separately, [in nats](prices.md). Preserve norms and routers until separately tested. For embeddings compare actual looked-up rows, stratifying rare words. For the head check vocabulary-wide distributions and clear misses. Start with both unchanged. Tied weights require one decision and one charge, with both uses tested. The live Mixtral path keeps the trunk unchanged. [layer.py](../scripts/layer.py) fits individual dense projections as well as experts.

**Learned rounding.** In [precision.py](../scripts/precision.py), order groups by observed input energy. Add damping times the mean diagonal to the Gram. For the upper Cholesky factor U of its inverse, after rounding coordinate i subtract `(wᵢ − qᵢ) Uᵢⱼ / Uᵢᵢ` from each later j, in the scaled domain. Restore the original order. Compare nearest rounding on the same judge rows. Run `layer.py` twice with the same inputs and widths, once with `--rounding learned` and once with `--rounding nearest` in a different output folder. The latter uses the same group scaling without error feedback. Use judge errors to choose the method. Both modes also work in `quant.py run`. Test the combination with compressed caches too. Treat a singular Gram or overflow as a failed experiment.

## Choose together

For a quick estimate, start with the smallest usable form everywhere. Divide harm removed by extra resident bytes for each upgrade. Recheck ranks after every change. No greedy ordering guarantees the best result when several devices or widths compete.

[allocate.py](../scripts/allocate.py) uses a binary variable per option. Minimize summed harm, exactly one option per unit. Each resource column has its own limit. Use a column per card for resident bytes, then columns for additional prompt and decode nanoseconds per critical stage, net of fixed time. Charge replicated records on every affected rank. Obtain time costs from the [kernel bench](machine.md) weighted by measured calls. Fix the reader and placement in the option name. Exclude unsupported combinations. Validate nonadditive costs by replay.

```sh
python3 scripts/allocate.py --plan templates/options.json
```

In the arithmetic example the three base records cost one byte per card each. One spare byte on each card buys either one improvement of four units or two of three each. The latter wins. Replace each line using measured forms and `layer.py` output. Verify the expected unit inventory before solving. The solver can only see units you supply. For one memory limit `requant.py make --budget` does the same from prices in nats and keeps joined matrices in one form. Infeasibility requires new limits or options. A solver failure is inconclusive. The single-machine `quant.py run` path uses one weight-byte column. Use the independent planner for timing and multi-device constraints.
