# What the trials say

[The record](trials.md), T1 to T61, as an outsider would judge it on 2026-12-30. KL is the distance from the original's answers, 0 is identical. MEASURED unless marked, one run each. The model's own answers are the original's, but for those of T54, T56 and T61.

## The answer

**Two steps do nearly all the work:** choose every scale by what its weights do to the output, and let later weights make good the error of earlier ones. Together they take 56 to 66 % off the KL of the plain rule, which most published quants follow. With the second side of the matrix it is 62 to 69 %. The steps cost no byte, and minutes on a small model. **At 30B they beat the maker's own retrained quant,** by 17 % at first (T32), by 32 % once the texts were trusted less (T51, T55). **In a 35B model of experts ours are 14 % closer than the better of two published NVFP4 files** (T54, T61). **Two more buy speed and closeness:** eight bits for the head, and in a model of experts for all that is not an expert (F16, F17), and 3 to 10 % more bytes where the prices say, a quarter to a half less KL (F5).

| KL, and change against plain | B: 2M, experts | A: 0.6B, dense | A, other texts | C: 30B, dense, public text |
|---|---|---|---|---|
| Places learnt from | 49,000 | 113,000 | 33,000 | 233,000, or none |
| Plain | 0.230 | 0.158 | 0.157 | 0.0460 |
| Scales searched by weight error | | | −19 % (T10) | 0.0380, −17 % |
| Scales searched by what the column reads | 0.164, −29 % | 0.093, −41 % | 0.087, −45 % | not tried |
| Errors passed on over the columns: one side | 0.102, −56 % | 0.066, −58 % | 0.054, −66 % | not judged |
| Over the rows too: both sides, rows damped 1 | 0.082, −64 % | 0.060, −62 % | 0.048, −69 % | **0.0304, −34 %** |
| Both, texts trusted less, from more collections; at 30B from more text too | | 0.058, −63 % | | **0.0242, −47 %** |
| Both, and 3 % more bytes where prices say | | 0.045, −72 % | | not tried |
| The maker's own quant, retrained | | | | 0.0355, −23 % |

On the 30B model's own answers both sides took 60 % off, trusted less 64 %, the maker's retraining 48 % (T14, T32, T55).

**What did not work, and why**

| Tried | Came out | Why |
|---|---|---|
| Rows damped as lightly as columns | 7 % worse than one side (T23) | Likely their square fits chance: the less text, the more damping it needs (T31) |
| Choosing a setting by the tool's own forecast | Opposite order (T25) | It was made from the data that made the quant |
| Four times the public text | Own answers 6 % worse (T24) | Their share fell from 13 to 4 % |
| Values that need no lookup | 9 to 22 % worse (T10) | Not known. Their weight error was 14 % smaller |
| Scales hidden in sums of codes | 18 to 24 % more error (T18) | The sums forbid too many roundings |
| Faster loading | Nothing (T19) | On a V100 only bytes count |
| MXFP4 | Twice as far as NVFP4 (T26) | One power of two serves 32 weights |
| A rare expert borrows from a layer that is itself unknown | 11 % worse (T22) | The average is wrong too |
| Squares stored in FP16 | No Cholesky factor (T30) | Its rounding is larger than the small eigenvalues |
| A second pass over all groups at once | Cost up a millionfold in layer 2 of 30B (T35) | Rows that feel each other mended the same error together |
| Three more passes, that fault mended | 7 % closer by the squares, 1.6 % farther by the judge (T35) | They learn the texts by heart (T50) |
| A setting chosen by texts kept out of those learnt from | Up to 10 % beside the judge (T53) | They come from the same collections, whose manner is learnt as well |
| Experts of a 35B model, fitted as closely as their texts allow | On new sources no closer than RadixArk's (T54) | One expert read ten places for each of its columns. Trusted less, the same squares gave 10 % |
| Twice the text at 30B, and half the distrust, by arithmetic | 2.6 % farther (T56) | Too much trust: with the quarter left alone twice the text brought 4.8 % |
| A damping for each matrix | Nothing (T34) | Not known |
| Norms tuned after both sides, 30B | 0.6 % (T44) | Likely both sides leave them little to mend |
| The mixers of a model of experts in NVFP4 | Alone 0.062, all its experts 0.036 (T43) | Not known. Every word passes them, in every layer |

## Findings

*Sure:* two models or more, borders clear of zero. *Likely:* one model, borders clear. *Hint:* less.

**F1. Search and passing errors on add up.** Alone KL 0.096 and 0.090, together 0.061 (T10). Same order in T21, T23, T28, T31. Sure up to 0.6B. At 30B both sides took 45 % off the plain rule, 34 % on public text (T32), less than the 62 % of the small model. *Wrong if* one side does not beat search there.

**F2. Search by what the column reads, not by weight error.** The latter gains half: 19 % against 41 % on the same texts (T10), 17 % at 30B (T13). Sure. The column's energy comes out of the same pass.

**F3. Take both sides, and damp the rows by 1.** So damped, the second side won everywhere: 9 % on A, 11 % on other texts (T25, T28), 17 to 21 % on B from 3,000 places up (T31). Damped 0.01 it lost on A. The less text, the more it matters: after one short text heavy damping took KL from 0.349 to 0.208 (T22). Where light damping was better, it was by 6 % at most; with plenty of text try 0.1 beside it (T31). Sure up to 0.6B; at 30B nobody has judged one side beside both. The columns' damping makes no difference from 0.001 to 0.05; 0.1 helps where text is few (F18).

**F4. Never choose a setting by the KL that the rounding foretells for itself.** It favors the lightest damping, right or wrong (T25, T31). Found over foretold: plain 1.0 to 1.3, searched 1.2 to 1.4, one side 1.5 to 2.1, both 1.7 to 2.5, with light damping up to 3.8 (T21 to T31). The gap closes as the text grows: one side 2.1 at 3,000 places, 1.6 at 49,000. At 30B it was 2.8 for both sides, and 0.1 for plain, because a few loud places ruled the squares (T32). Sure. **By the squares of eight texts from other collections the forecast holds:** within 5 % of the judge on three models (T33, T53). That is `gauge`; it tells large differences, the judge tells small ones. Sure.

**F5. A few matrices carry much of the cost: give them more bits.** On A layers 0 to 5 and the last hold half of it, and 3 % more bytes, mostly there, cut KL by 26 % (T27) and 23 % (T36) as FP8, by 21 to 24 % as INT8, 6 % more by 36 % and 10 % by 53 % (T42). At 30B K and V hold a tenth with 0.7 % of the weights; left exact they took 9 % off (T13, T15), after both sides 5 % (T32). Sure. Which ones differs: on A up projections cost as much a byte as K and V. **Price your own model, copy no list.** *Wrong if* the same bytes in middle layers do as well.

**F6. Judge a retrained quant on the model's own answers.** The maker's of the 30B model is 23 % closer than plain on public text, 48 % on its own answers (T14). Another maker's rounding of the original is 14.1 % closer than the maker's quant on public text and 9.2 % farther on the model's own answers (T58). Others' tests of such quants part the same way. UPSTREAM: 29 % closer on [68,096 places of text](https://huggingface.co/HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid), and level with it on [322,164 places of the model's own answers](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-Basalt/discussions/1). T13 compared on public text alone, which flattered ours. Rounded by both sides, from texts of which 37 % were its own answers, ours was ahead on both, and more on its own answers (T32). Sure for this model.

**F7. Give KL and loss.** Over 19 quants of A they rank alike (0.97). Yet a quant level with the maker's in KL lost 0.0073 more on the real next word (T13), and on B both sides won in KL and lost 0.012 in loss (0.003 to 0.020). With both sides the loss was level on public text and better on its own answers (T32). In the second test under F6 it was the other way: level in KL, perplexity 1.4 % better for the rounding. School sums are blunter still: a quant at half the KL of another got no more right, one at under a third did (T45). On words that a quant wrote itself its loss lies below the original's, by 0.02 to 0.06, and KL does not lean (T54, T59). Sure that the two can part; why is otherwise not known.

**F8. How much text goes by the width of the model, which text by the work.** With 35 places for each column of the widest matrix four times as many bring little: 4 % on A, 5 % on B, one side nothing (T24, T31). At 30B twelve were too few: 26, with a limit on loud places, gave 12 % less KL (T32). **Trust comes before number:** twice the text brought 5 % there at the same trust, 3 % in a 35B model of experts (T61), and nothing at a greater one; on A three times the text brought 9 % at damping 0.01, 3 % at 0.1 (T56). So a model 20,000 wide wants about 700,000 places at most (ESTIMATE, 35 × 20,000); [others](research.md#texts-to-learn-from) take a million and more. **In a model of experts count what one expert reads:** Qwen4's saw ten places a column, and won nothing on new sources until they were trusted less (T54). Among the places the shares decide: three times its own answers brought those 11 % closer, code 5 % farther, all together level (T41); 12 texts of code in place of 32 left code 11 % farther. More collections bring less: sixteen for three 1 to 3 % (T52). Likely.

**F9. A rare expert borrows from a layer that is well known:** 11 to 39 % less KL. From an unknown one it loses 11 % (T22). Likely, one small model.

**F10. Price a form before anyone writes its reader, and count its bytes.** The price takes seconds, a reader most of an hour. On a V100 time follows bytes alone; in a 0.6B model on an RTX 3090 a tenth more bytes did not show (T42). Four-bit scales behind one base a row: 3 to 5 % faster for 0.3 % more error. Scales told by the codes: 11 to 13 % faster for 12 % (T18, T19). Likely. In KL the last costs 6 % at 30B (T47).

**F11. Weight error may compare scales, never tables of values** (T10). Likely.

**F12. Most published quants follow the plain rule, so a rounding of your own is worth the hour.** Six of seven of Qwen3-0.6B do by their codes (T38), two of them lie within 1 % of it by the judge (T23), and so do 97 to 99 % of the codes of the 30B maker's (T9). The seventh passes errors on, and both sides are still 41 % closer. The bar moves: look which is new. A retrained quant is no wall either: at 30B both sides beat it by 17 to 32 % (T32, T55), another's rounding by 6 % (T58). Likely, one model.

**F13. Keep squares in FP32,** one triangle of them: the room of FP16. Twice the Cholesky factor failed, at 30B only after 34 minutes on four cards (T30). Adding 2 % of each column's own energy saves such squares for a first quant. What it buries: in layer 8 half of the eigenvalues of Q and K on the reading side, less elsewhere.

**F14. Two checks on the judge, two on the tools.** The original against itself led to two faults that every other test had passed (T20). A quant spoiled on purpose came out 8 to 12 % farther all five times: the judge sees. Trying every way by brute force showed that the search was too narrow (T11). Real squares broke what made-up ones never did (T30, T35).

**F15. Under 3 % is nothing until compared in pairs, and a hint even then.** The same quant made twice differs by 1 % (T21), one matrix by up to 1.4 % (T16). The borders count the luck of the texts, not that of the rounding: on B settings without effect lay up to 4 % apart, borders clear of zero (T54). In a model of experts computing in FP16 is by itself 0.0045 away from FP32, a seventh of RadixArk's quant (T43).

**F16. Round the head too.** It is read whole for every word. In INT8 it raised KL by 0.2 % and made a 0.6B model 6.8 % faster (T39). At 30B it is priced at 4 % of the cost in NVFP4 (T15). Likely, one model.

**F17. In a model of experts the rest is what a word reads: give it 8 bits.** In Qwen4-35B-A3B it is nine tenths of 5.2 GB, and RadixArk's NVFP4 leaves it in 16 bits. In 8 bits it adds about 4 % to the KL of RadixArk's experts and takes 44 % off the bytes (T43, ESTIMATE). In NVFP4 its kinds cost 0.012 to 0.062 each. Hint: one model, not timed.

**F18. A quant learns few texts by heart.** Judge it on new ones, and hold beside that what it gains on those it learnt from: at 30B it was 71 % closer than the maker's there, 17 % on new ones; in law 86 and 17 % (T50). Passing errors on does it, a search does not. So every figure from the texts learnt from flatters: the foretold cost (F4), three more passes (T35), weak damping. Half lies in the texts, and more of them cure it; half in the manner of their collections (T52). **Trust them less; more text comes second.** A quarter off all that two columns seem to have in common took 16 % off the KL at 30B, in every kind of text, and 10 % in Qwen4's experts; damping 0.1 alone took 6 % (T51, T54). That took the 30B quant from 17 to 32 % ahead of the maker's; on the texts both had learnt from it was a third farther than the first one (T55). Small models foretell the damping, not the quarter: with text enough it cost them up to 5 %. The gauge tells (F4), again when the texts grow (T56). Sure, on two large models. **We had read of it.** Someone who had rounded this very model says on the card that few texts are learnt by heart, and by how much to trust them less. Our sweep noted two other figures from that card and passed this one over. *Ask of every source: how many words, from how many collections, how damped, how shrunk?*

**F19. With more room than four bits, eight bits everywhere come before four bits anywhere.** At 30B all MLPs in 8 bits cost a KL of 0.00025, three tenths of the weights in NVFP4 0.0045 in 29 % more bytes (T60). Plain rounding does, no texts. The head in 8 bits beside those MLPs costs 0.00001 more; the head alone in NVFP4, all else in 16 bits, 0.0010. Likely, one model.

## Forecasts and results

| Forecast | Came out |
|---|---|
| Sum of single kinds of matrices | 7 % too high: good (T15). In 8 bits in a model of experts 74 % too high (T43) |
| KL at 30B by the small model's share of plain | 0.019; it was 0.028 (T32) |
| By the squares the rounding used | Up to 3.8 times too low, most with little text (F4) |
| By the squares of eight texts from other collections, one way against another | Within 5 % (T33, T53); by 359 at 30B within half a percent |
| Time of a rounding, by three layers of 28 | 12, 13 and 33 s for 12, 12 and 37 s; much too long while others compute on the card |
| By made-up squares | Both sides leave 2 % of the cost; it was 38 % (T16) |
| Second side, UPSTREAM (YAQA, Llama-3.1-8B, 4 bits): −26 % | −9 to −21 % (F3) |
| By weight error across tables of values | Wrong sign (T10) |
| Speed of three forms: 6, 12 and 14 to 17 % | 0, 5 and 11 %, and not for the reason given (T19) |
| Time of a step known from a smaller model | A third too short (T30) |

Of the first 24 trials (T9 to T32) five had a figure that somebody wrote down before the run, six only the tool's own, thirteen none. Where one stood, the error showed within the hour.

## Where the time went

Four hours. What cost most, and what would have saved it:

- **69 minutes without the large cards.** The small model could have settled F3 to F5 meanwhile, at two minutes a trial and 3 GB of a shared card. Those trials began after two hours. *Begin with the small model, not with the big download.*
- **Five starts failed after the 34-minute price run, and more than 35 minutes with them:** a fault told only at the end, cards opened by several threads at once, a library loaded the same way, the squares (T30), a second pass that blew up (T35). Each shows within the first three layers. *`rehearse` sends those through every step first, and foretells how long the rest takes.*
- **Seventeen scripts written by hand** to make, copy, wait and judge. One wrote "exit 0" after a run that had been killed, and the judge took up a quant that was not there. *`trials` does all of it.*
- **Six runs died for memory,** each on the largest matrix or beside another program. A seventh was stopped later, after 20 minutes on four cards: what the experts read waited in the host's memory, 190 GB a layer. *`rehearse` has the head and the table in it and foretells the memory of card and host; `--memory` sets a cap.*
- **Files over a network: three stalls of 7 to 27 minutes.** *Copy to the machine's own disk, and look after one minute.*
- **45 minutes to prove one pass under ten minutes** (T20), a mark the order had set and no step needed.
- **43 minutes for a reader whose form had not been priced** (T18).

Helpers were quick where their order held numbered questions, kept others' claims apart from others' measurements, and wanted the forecast, and what would refute it, before the data.

**The skill alone, tried the same evening.** Two fresh agents of two makers each got one sentence, this skill, Qwen3-0.6B and a quarter of an RTX 3090. Neither asked anything.

| | First | Second, after the repairs |
|---|---|---|
| Until all was done | 80 minutes, crowded machine | 38 minutes |
| KL against the best other of T38 | −72 % | −54 %, its closest −69 % |
| One chat | 7.1 % faster | 6.8 % faster |
| Lost to gaps in pages and tools | about 45 minutes | about 13 minutes |

The second released the lesser quant, because no page said of which weights more than half must have the ordered form. All gaps they named are closed; no third agent has tried it. A model too large for one card has not been carried through by the skill alone.

## Open, in the order worth trying

1. **At 30B: how much less to trust, with the lower limit on loud places** (T56), priced by texts of other collections. The limit alone was priced 8 % closer and is level by the judge so far (T37). And one side beside both.
2. **The drafter's accepted words.** UPSTREAM (second test under F6): on structured text the rounding of the original accepted 92.9 %, the maker's quant 96.3 %, and was 9 % slower. Count them before a quant goes into service.
3. **Four-bit scales pay for FP8.** They free 5.6 % of the bytes (ESTIMATE, 4.25 for 4.5 bits); F5 needs 3 %. The quant would be smaller, faster and closer at once.
4. **The speed of a model of experts with all else in 8 bits** (F17): by its bytes the largest gain that is left.
5. **Tool calls** among the texts: 0.3 % of the places so far.
6. **Values with a signed scale** with both sides: −16 % with one (T10). Needs its own kernel.
7. **Every direction trusted by itself:** at most 6 % beyond the quarter at 30B (T57). Wants a third set of texts.
8. **Own answers among the gauge's texts.** So far it goes by public ones alone.
