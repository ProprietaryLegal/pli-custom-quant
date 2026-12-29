# Decisions when the numbers disagree

| Observation | Do next | Evidence needed to proceed |
|---|---|---|
| The original fits at 4 bits | Keep it as the control. Price a smaller form only against a stated goal. | Full chats and startup peaks pass, and any change adds a measured benefit. |
| The weights are 20% too large for their allowance | If they use 1.2 times the allowance, recover at least 1/6 of their present bytes. Start with low-harm reductions on the tight rank. | Positive reserve on every rank, including temporary copies. |
| One rank fails | Recut layers or split records before dropping precision everywhere. | Load in production order. Check communication again. |
| The smaller format is slower | Check unpack cost, tile waste, row count and rereads. Try another reader with [Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder). | Correct outputs, faster layer replay and better service time. |
| Many experts have little evidence | Fit on layer background too. Collect more independent tasks or preserve the originals. | Stable held-out rankings when sample size grows. |
| Prices and the judge disagree | Trust the judge. Prices are for small errors and miss an expert exchanged for another. | The order of the quants by the judge, on fresh texts. |
| Weight error fell, KL did not | Weigh the search by what the matrix reads, then by both sides. | KL of the whole model. |
| Someone else's quant looks closer, or yours does | Judge both on your texts and on the model's own answers. Check whether theirs was [retrained](others.md). | Same judge, paired comparison, KL and loss ([T13, T14](trials.md)). |
| A tighter form is proposed | Price what it promises, in seconds, before anyone writes its reader. | Its cost in squared error, then in KL ([T18](trials.md)). |
| A step says nothing | `kill -USR1 PROCESS`: it writes where it stands. `trials` asks by itself after five minutes. | The place in the code, before anything is ended. |
| Passing errors on costs more than the search it began with | A fault in the rule, not in the model. `rehearse` names such a quant. Stop the long run. | The layer, by its own squares ([T35](trials.md)). |
| The squares have no Cholesky factor | Keep them in FP32. Add 2 % of each column's own energy to those already made: good for a first quant. | The loudest layer factors before the long run ([T30](trials.md)). |
| Dense layers dominate loss | Separate projections and try learned rounding before adding bits. | Compare actual outputs and the assembled model. |
| One kind got worse | Hold the candidate. Locate the sensitive units on judge data, add a per-kind limit, then use fresh test texts. | Each registered interval clears its limit. |
| Reference repeats disagree | Audit row order, batching, cache and precision. Measure a paired floor on the same panel. | Repeat noise is inside the rule. |
| The manifest passes but serving fails | Inspect reader version, alignment, shard order, scales and live allocations. | A clean load and full run from the delivered files. |

## Examples behind the decisions

**Loading order changed the result.** In [PLI’s December 2026 eight-card tests](https://github.com/ProprietaryLegal/pli-volta-builder/blob/main/skills/pli-volta-builder/references/lessons.md), a contiguous allocation saved 28–78 MiB per card with only experts loaded. The real server loaded dense weights ahead of them. The larger allocation could no longer fill the holes and cost 84 MiB extra on the leading board. Another change kept references to the old weights and wasted 117–131 MiB per card. Measure what stays allocated after the full start.

**Measure the row count that matters.** The [December 21 EXL3 study](https://github.com/ProprietaryLegal/volta-v100-research/blob/main/optimizations/volta-8x-amplify.md) used a different 2.8-bit pack, eight V100s at 185 W each, with four alternating boots in off/on/on/off order. For one token plus five drafts a six-row reader raised writing speed from 116.6 to 142.6 tokens/s after 1,024 tokens. A grouped reader cut a cold 131,072-token read from 54.5 to 41.1 seconds but the sensor log had gaps. That time comparison stayed inconclusive.

**Unpacking can eat the saving.** In the November 2026 [sPLIt work](https://github.com/ProprietaryLegal/volta-v100-research/blob/main/optimizations/volta-split.md), an IQ1_M layout proposal grew from 56 to 76 bytes per 256 weights. Compiled decode instructions fell from 360 to 344, about 4.4% against a required 20%. PLI’s November 3 static sizing record stopped the experiment there. No runtime gain was measured.

**Exactness needs evidence.** The [November FP4 study](https://github.com/ProprietaryLegal/volta-v100-research/blob/main/optimizations/volta-full-nvfp4.md) checked 44,696,862,720 decoded values of the 1017 pack at zero relative error. Combining adjacent scale blocks was exact for those values. Retest every new source. [Max uPLIft](https://github.com/ProprietaryLegal/volta-v100-research/blob/main/optimizations/volta-max-uplift.md) then promoted by measured use per extra byte. Today we can also price the output error a promotion removes.

**A local improvement can vanish.** PLI’s CPU dense study of 2026-12-26 at 08:18 UTC used 16,384 public fit rows, 514 rows of an unseen opinion, eight bits and damping 0.05. Layer 8 relative output L2 error (the study took the square root of summed squared output differences divided by summed squared reference outputs), in units of 0.0001, fell from 19.6 to 15.4 on the wide projection and from 52.5 to 48.6 on the output projection after learned rounding. The more sensitive output got nine bits. In the separate 10:49 UTC replay, one RTX 3090 emulated four ranks layer by layer. With learned 8/9-bit matrices across 48 layers and 8-bit far keys, 142 of 5,124 top choices differed from FP32. Two local checks still exceeded their limits. These are internal measurements on one model. The raw studies are unpublished. Do not infer a serving speed or a quality pass.

**The average hid a loss.** The [eight-card report](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/quantization.md) records a change in distance from the reference versus an earlier candidate. The six-kind mean changed by −0.0032 (95% interval −0.0074 to +0.0003). One long text got worse by +0.0022 (+0.0006 to +0.0041). That row would have blocked release under the original rule. The December 26 release was an explicit later decision. Preserve such exceptions alongside the failed rule. A single long document cannot establish transfer to other long documents.
