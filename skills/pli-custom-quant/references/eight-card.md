# A worked mix for eight cards

PLI Labs needed four long chats on two boards of four V100-SXM2 32 GB cards. The [engine and measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4) and [model card](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4) describe this particular DeepSeek-V4.1-Flash-1214 build. Its files require its engine.

## Put a price on keeping an expert

The [matrix shapes](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json) and [encoder](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/main/convert/experts) give three matrices of 5,120 × 2,304 weights per expert. With 16 code bytes and a scale per 32 weights, that is 18,800,640 bytes. Multiply by 40 layers and 384 experts per layer. The raw payload alone is 268.95 GiB before layout costs. The card reports 279 GiB in the build. Do not use an unpadded file estimate as resident memory.

Keep tensor parallelism inside each board and use two pipeline stages. Subtract attention, tables, shared experts, drafter, workspaces and four chat slots on **each rank** before allocating experts. Rehearse the largest simultaneous chats. The engine page records peaks of 32,263 and 32,201 MiB on the fullest cards of the two stages with four chats of 524,280 tokens each. The limit was 32,290 MiB. That left just 27 MiB on the tighter stage.

## Measure and choose

The [conversion record](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/main/convert/experts) documents the following choices.

1. Read 213 public documents separately, each at most 4,000 tokens. For each layer capture 419,019 fit rows, six choices per row and the weights in the sum. Hold back separate documents for pricing and science articles for transfer.
2. Compare seven settings on 24 experts. Give each kind equal weight except tools and reasoning, which count twice. Mix a quarter routed rows with three quarters layer background, damp by 0.3 and weight gate and up by output sensitivity. Use a separate decoder to measure actual outputs.
3. Try different widths on the input pair and the output projection. Across ten experts, squared error relative to 3/3 was 3.9 at 2/2, 2.4 at 2/3, 1 at 3/3, 0.61 at 3/4 and 0.26 at 4/4. The original costs zero conversion error. A 4-bit re-encoding still loses information.
4. Combine measured use, contribution and error. Give public legal text the greatest weight for placement. Spend each rank’s remaining bytes where the reduction is greatest. Balance frequently called experts across cards. The published record omits the exact chooser and counters. [This skill’s solver](fit.md) accepts fresh measurements.
5. Keep 7,449 original experts via LibertAIDAI. Of 7,911 EXL3 records averaging 2.4 bits per weight, PLI encoded 7,204 at 2–4 bits using exllamav3 1.7.4 and used 707 from Avifenesh. The two RTX 3090 cards together encoded 17–19 experts per minute. Reorder records for the reader, split across four ranks and compare every record to its source.

## Determine what the mix bought

The [quality report](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/quantization.md) has 79 public texts and 142,214 scored positions. The mean gives each of six kinds equal weight.

| Panel | Positions | Same choice | Clear miss | KL |
|---|---:|---:|---:|---:|
| Six kinds | 142,214 | 95.2% | 1.19% | 0.052 |
| Code alone | 28,105 | 92.2% | 3.34% | 0.136 |
| Reasoning alone | 4,472 | 96.7% | 0.02% | 0.008 |

The reference ran all original routed experts on twelve cards, with two answer-changing shortcuts disabled. Both shared conversions of attention, shared experts, Engram and drafter. A changed batching of the reference agreed with itself 98.5% of the time, KL 0.013, on only five texts and 5,546 positions. Subtracting these two panels would give a misleading estimate. The report contains no answer benchmark. See [the failed rule](lessons.md).

Over HTTP on 2026-12-26, four cards at 230 W and four at 185 W, memory at 1,053 MHz, no core clock cap, the [engine measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4#speed) give 11.2 seconds to read a fresh 128,000-token prompt using space for 19 layers, 13.4 seconds with space for six. Greedy writing averaged 239 tokens/s after 1,024 tokens, 245 after 128,000, across prose, law, code and reasoning. The HTTP measurements exclude tokenization. Lengths are rounded.

The [four-chat measurements](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/main/docs/measurements.md) used simultaneous cold 128,000-token prompts followed by greedy legal writing, 768 output tokens per chat. Over two runs the sum of each chat’s own rate averaged **340.1 tokens/s** (332.7 and 347.5). All output divided by elapsed time from the earliest emitted token to the last averaged **323.0 tokens/s** (314.1 and 331.9). Use the latter to plan aggregate capacity.
