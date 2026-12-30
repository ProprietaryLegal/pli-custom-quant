# Quantization plan

Copy this file outside the repository and date each change. The first part takes five minutes; do not wait for an answer to it. Leave out what the job does not need: the rest is for a fit to a machine and for a contested release. Mark unknowns **inconclusive**, with what would settle them.

## The order

- Its words, and when
- Better than what: the best quant there is, whose, its form and bytes
- For what: the engine and the forms its loader reads, the machine, the kind of work
- Where: free cards, memory and disk, and until when
- Settled by us, each with its reason: texts, forms, quants of the list, what counts as better
- What is published where, under which name and account, and by whose word

## Decision

- Owner, UTC, permitted devices and time, local output directory, publication authority
- The job: fit this machine, be good at this work, or both in that order
- Goal in plain words, original checkpoint, revision, shard hashes, licence, tokenizer, chat template and runtime commit
- Deployment workload, active chats, maximum tokens per chat, prompt and answer distributions, cache and drafting policy
- Minimum sustained reading and writing rates, maximum time to initial output, startup and warm latency limits
- Unchanged control, candidate formats with working readers and one reason to change the original

## Others

| Quant, revision | Form and reader | Retrained? | Learnt from: words, collections, damping, shrinking | Licence | KL by our judge | Take, improve or leave, and why |
|---|---|---|---|---|---:|---|
| | | | | | | |

## Measurements

Attach [measurements.json](measurements.json) for each scenario. Record separate stage cuts. Use decimal GB/s and integer bytes. One GiB is 2^30 bytes.

| Device and stage | Minimum free | Chats | Drafter | Buffers and graphs | Margin | Left for weights | Startup and full peaks |
|---|---:|---:|---:|---:|---:|---:|---:|
| | | | | | | | |

| Form and reader | Matrix shape | Rows | Packed and resident bytes | Median and spread in µs | Cache | Correctness |
|---|---|---:|---:|---|---|---|
| | | | | | | |

Record host RAM, disk free and throughput, transfer matrix in both directions, measured reads per step and fixed time outside the kernels. Attach [options.json](options.json) with one cost column per constrained resource.

## Data and proof

| Kind | Expected share | Source and rights | Fit / judge / sealed documents | Lengths | Minimum coverage and rank stability |
|---|---:|---|---|---|---|
| | | | | | |

- Capture point, top-k and sum rule, masks, phase, duplicate check, rare units to preserve, transfer kind
- Allowed forms per unit, fixed tables and ties, fit settings, reader and independent decoder
- Frozen quality limits in [rule.json](rule.json), reference repeat, precision, bootstrap units, minimum independent texts and receipt location
- Blind answer rubric, required wins or acceptable loss, critical failures, performance protocol and repetitions
- Fail and inconclusive actions, new panel policy after tuning, release allowlist

## Execution record

`trials` keeps this itself: `BOOK.md`, the steps' files and logs. For anything done by hand:

| UTC | Owner | Input digests | Action and command | Expected, written before | Output and digest | Result and next decision |
|---|---|---|---|---|---|---|
| | | | | | | |

Save the original rule, each result and any later exception separately. List each unmeasured claim.
