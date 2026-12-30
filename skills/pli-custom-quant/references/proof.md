<!-- PLI Labs. Adapted from PLI weights_closeness.py and tools/closeness.py. -->
# Prove the quant on texts it never saw

## What decides

Read the book of `trials` in this order:

1. **Does the judge see?** The original against itself 0, the spoiled quant farther. If not, no figure below it counts.
2. **KL against the best there is,** on new texts, paired, with its borders. What it gains on texts it learnt from stands beside it and decides nothing: at 30B 71 % there, 17 % on new ones ([T50](trials.md)). Borders that hold 0: no difference. Under 3 % is a tie even then: borders count the luck of the texts, not that of the rounding ([F15](findings.md#findings)). Of two that tie take the one that is smaller, faster or simpler.
3. **By kind of text.** A mean hides a loss. On the model's own answers a retrained quant is far ahead of what public text shows ([F6](findings.md#findings)).
4. **Loss on the real next word.** It can part from KL ([F7](findings.md#findings)). Give both.
5. **Speed on the engine,** beside the best other. Bytes read for each word foretell it, kernels decide it.

**Better** is a quant that wins 2 and loses none of 3 to 5. Say of anything else what it wins and what it loses.

**The closest?** Say so only when every published quant of that form that claims to be close has gone through this judge. What its page says is no measurement of yours, and may be right for its own texts alone. One says 29 % closer than the maker's: we found 32 % in prose, nothing in code, and on the model's reasoning it was 34 % farther ([T58](trials.md)). We had written "the best published" with only one judged.

**Judge what goes out, whole.** `checkpoint` proves that a package holds what `make` wrote and else the original's. Matrices of yours in someone else's file are another quant: put that folder on the list. Ours had been judged beside a table in 16 bits, the other maker's beside one in 8, and looked 11.6 % closer; the file that goes out is 10.4 % ([T54](trials.md)).

**How many texts?** `judge compare` ends with what the set can tell: "These 121 texts tell two such quants apart from 2.4 % up." Take more texts only if the difference you care for is smaller.

**Fresh texts for the last word?** The texts that chose the best of five flatter it by about one standard error, in our trials under 1 % (ESTIMATE). That matters where two quants are close, not for a lead of 40 %. For a close claim judge the winner once more on texts no trial has seen.

## The judge

For a Transformers model `requant.py judge` runs the original and the quant layer by layer. `trials` calls it for every quant of a list; by hand, `$R` as in [the commands](prices.md#the-commands):

```sh
J="--model $MODEL --texts test.safetensors --out judge"
$R judge original $J
$R judge trial $J --quant plain spoiled        # judges both, and the original once more
$R judge quant $J --name both --quant both --rule rule.json
$R judge compare $J --pair plain both
```

* **Its texts come from collections that nothing was learnt from.** Give `--learnt fit.safetensors` and it stops if they share one. A judge from the same collections hid that experts of ours were no better than RadixArk's ([T54](trials.md)).
* **The original against itself must give 0.** Whatever it gives is the floor.
* **A quant spoiled on purpose must be farther.** `make --rule spoiled` sets every hundredth code one level too high. If the judge cannot see that, take more texts.
* **A rule written before** (`--rule`) turns the figures into pass, fail or inconclusive: [rule.json](../templates/rule.json), [registered](#another-runtime) if the decision is contested.
* **The model's own answers belong among the texts,** in chat form, counted only where the model speaks. `requant.py texts answers` makes them. A retrained quant can be twice as far ahead there as on public text ([F6](findings.md#findings)). **Let the original write them;** if a quant must, none of those you compare. The loss on its words is worth nothing: on what a quant wrote itself its loss lies below the original's. KL did not lean ([T59](trials.md)).
* **Give the loss on the real next word beside KL.** The two can part ([F7](findings.md#findings)).
* **`--fast`** keeps factors in FP16 and sums in FP32. Judge once without it: both must agree.
* **Compare in pairs.** `compare` draws the same texts for both quants, so it sees differences that single intervals hide.

Without a trial the rule gives no verdict. [What we measured](prices.md#measured).

## Then the engine

Start the quant in the engine that will serve it, and the best other beside it, with the same room for their chats and no cache of prompts:

```sh
vllm serve public --served-model-name m --port 8001 --kv-cache-memory-bytes 600000000 --gpu-memory-utilization 0.1 --no-enable-prefix-caching --max-model-len 4096
$R engine loss  --texts test.safetensors --judged work/judged ours=http://localhost:8001
$R engine speed --texts test.safetensors --out speed.json theirs=http://localhost:8002 ours=http://localhost:8001
```

- **On a card that others use** vLLM needs both limits: with the first alone it still asks for 90 % of the card. `loss` takes 1 to 2 GB beyond them. The first start compiles for a minute or two, and keeps that under the home folder unless `VLLM_CACHE_ROOT` names another place.
- **`loss`: does the engine read what was judged?** The loss on the real next word at the judge's own places. MEASURED in three quants: within 0.001 of the judge's. More than that is another file, another form or a fault of the reader. Where an engine gave whole scores, its KL was the judge's to half a percent ([T43](trials.md)).
- **`speed`: the servers in turn, lap by lap,** so that what others do on the card falls on all alike: one chat and sixteen, writing, then a long text read. Judge by the change lap by lap, not by two medians, and on a quiet card: a full one hid 7 % ([T39](trials.md)). A drafter is a test of its own: count its accepted words with each quant.
- **Room for both servers?** A 0.6B model's takes 1.7 GB so started; `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` tells. Two that do not fit together run one after the other, theirs, ours, ours, theirs: each with `engine speed ... --out FILE`, the last with `--beside` and the files of the others. It says INCONCLUSIVE when two starts of one server lie as far apart as the two quants.

## Right answers

Closeness cannot establish correctness. School sums can, for a start: each has one right answer, and anybody understands the figure. The original is the first server:

```sh
curl -Lo sums.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
$R engine sums --questions sums.jsonl original=http://localhost:8003 ours=http://localhost:8001
```

All 1,319 take a small model three minutes and show what the quant cost. Two quants they tell apart only when one is about three times closer, and the same server asked twice differs by up to 11 ([T45](trials.md)). KL is far keener: decide by it, and give the sums to the reader. For answers of your own work: pair them with matched settings, blind and shuffle, apply a rubric written before, and report wins, ties, losses, grave errors and cut-off answers by kind.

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
