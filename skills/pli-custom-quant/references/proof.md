<!-- PLI Labs. Adapted from PLI weights_closeness.py and tools/closeness.py. -->
# Prove the quant on texts it never saw

## What decides

Read the book of `trials` in this order:

1. **Does the judge see?** The original against itself 0, the spoiled quant farther. If not, no figure below it counts.
2. **KL against the best there is,** paired, with its borders. Borders that hold 0: no difference. Under 3 % is a tie even then; the same quant made twice differs by 1 % ([F15](findings.md#findings)). Of two that tie take the one that is smaller, faster or simpler.
3. **By kind of text.** A mean hides a loss. On the model's own answers a retrained quant is far ahead of what public text shows ([F6](findings.md#findings)).
4. **Loss on the real next word.** It can part from KL ([F7](findings.md#findings)). Give both.
5. **Speed on the engine,** with the approved file. Bytes foretell it, kernels decide it.

**Better** is a quant that wins 2 and loses none of 3 to 5. Say of anything else what it wins and what it loses.

**How many texts?** `judge compare` ends with what the set can tell: "These 121 texts tell two such quants apart from 2.4 % up." Take more texts only if the difference you care for is smaller.

## The judge

For a Transformers model `requant.py judge` runs the original and the quant layer by layer. `trials` calls it for every quant of a list; by hand:

```sh
J="--model $MODEL --texts test.safetensors --out judge"
python3 scripts/requant.py judge original $J
python3 scripts/requant.py judge trial $J --quant plain spoiled
python3 scripts/requant.py judge quant $J --name both --quant both --rule "$RUN/rule.json"
python3 scripts/requant.py judge compare $J --pair plain both
```

* **The original against itself must give 0.** Whatever it gives is the floor.
* **A quant spoiled on purpose must be farther.** `make --rule spoiled` sets every hundredth code one level too high. If the judge cannot see that, take more texts.
* **A rule written before** (`--rule`) turns the figures into pass, fail or inconclusive: [rule.json](../templates/rule.json), [registered](#another-runtime) if the decision is contested.
* **The model's own answers belong among the texts,** in chat form, counted only where the model speaks. `requant.py texts answers` makes them. A retrained quant can be twice as far ahead there as on public text ([F6](findings.md#findings)).
* **Give the loss on the real next word beside KL.** The two can part ([F7](findings.md#findings)).
* **`--fast`** keeps factors in FP16 and sums in FP32. Judge once without it: both must agree.
* **Compare in pairs.** `compare` draws the same texts for both quants, so it sees differences that single intervals hide.

Without a trial the rule gives no verdict. [What we measured](prices.md#measured).

## Check answers next

Closeness cannot establish correctness. Generate paired answers with matched
settings. Blind and shuffle them. Apply the frozen rubric and executable
checks. Report wins, ties, losses, critical errors and truncations by kind
with uncertainty across tasks. Hold the pack until the answer rule passes.

## Measure speed last

Alternate the approved pack and baseline on the same machine. Match lengths,
concurrency, cache state, warm-up and draft settings. Report latency to the initial
token, prefill and decode rates separately, wall time, peak memory and
spread across repeats. Count only delivered output. Check every planned
workload against its target. Repeat the proof if a speed change can alter answers.

## Another runtime

For a model that Transformers cannot run, or a server's own output: a rule registered first, then captures from any program. The live Mixtral and toy adapters [register and check directly](run.md#register-a-decision-before-scoring).

### Register the rule

Pick independent texts excluded from fitting, selection and tuning. Freeze
the pack, reference, runtime, text list, answer rubric and speed targets.
List shared conversions. The comparison can miss losses common to both runs.

Set `RUN` to a local folder outside the repository. Copy
[rule.json](../templates/rule.json) there. Replace its illustrative limits
with your minimum sample size and tolerable losses **in every kind**.

Write `panel.txt` in that folder. Use one line per text, single spaces,
no heading, in this order.

| Field | Meaning |
|---|---|
| Kind | Public label such as `code` or `prose`. Start with a letter. Use up to 48 ASCII letters, digits, underscores or hyphens. |
| Positions | Number of next-token predictions scored |
| Vocabulary | Full output width, fixed across texts |
| Digest | Lowercase SHA-256 of the exact formatted input, tokenizer, vocabulary order and ordered scoring positions, serialized consistently |

Run from the skill directory. Save the receipt in a dated plan **before**
collecting scores. It binds the rule and panel bytes. It cannot prove timing.

```sh
python3 scripts/quality.py "$RUN" --rule "$RUN/rule.json" --register > "$RUN/receipt"
```

### Compare distributions

Run the reference twice independently and the pack once. Feed the same
prefixes even after a disagreement. Log any planned batching change for
the repeat. Capture raw float32 logits before filtering or sampling. A top
list cannot recover full KL.

Recompute the digest from each actual input. The scorer checks filenames
and shapes. Your capture program checks alignment. Save one matrix per text
in each role folder, `reference`, `reference_repeat` and `candidate`.

```python
# run is a Path. logits has shape (positions, vocabulary).
folder = run / role
folder.mkdir(exist_ok=True)
np.save(folder / (digest + ".npy"), logits, allow_pickle=False)
```

Keep inputs, digests, logits and answers local. Share reviewed aggregates only.

```sh
python3 scripts/quality.py "$RUN" --rule "$RUN/rule.json" --check "$(cat "$RUN/receipt")"
```

For a description alone, run `python3 scripts/quality.py "$RUN"` or import
`compare(reference, candidate)` and
`report([(kind, reference, reference_repeat, candidate), ...])` from
`scripts.quality`.

| Metric | Mean over all positions in a kind |
|---|---|
| `agreement` | Fraction with the same top choice. Ties take the earliest column. |
| `clear_miss` | Fraction where choices differ and the reference leads its runner-up by at least one nat, odds of at least e to one. |
| `kl` | Mean ∑ p log(p/q) in nats. Here p is the reference and q is the run under test. |

Read `by_kind` for the pack, `floor` for the repeat and `delta` for pack
minus repeat. [The scorer](../scripts/quality.py) follows the
[DeepSeek Megaspeed Honeypot V-8 comparison](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4)
for agreement and clear misses. Its KL uses every column. Compare KL only
under the same scoring method.

The scorer resamples whole texts with replacement within each kind, pairing
both runs on each draw and weighting positions equally. With 4,000 draws
and seed 1223, `ci95` gives the 2.5th and 97.5th percentiles per metric.
One text gives no interval. Small samples can give misleadingly narrow ones.

* **Inconclusive** (exit 3) if evidence is incomplete, registration changed,
  a kind is too small or the repeat interval exceeds an absolute limit.
* **Fail** (exit 1) if any pack interval lies wholly outside its limit.
  Include `max_extra_kl` on paired KL differences. Revisit that kind's
  allocation and reserve fresh texts for the next decision.
* **Pass** (exit 0) if every interval fits, including equality. Otherwise
  a straddling interval is **inconclusive**. Descriptive runs give no verdict.
