# Trials

Newest first. A number never changes; [findings](findings.md) and other pages point to it.

**To add one:** take the next number and put it on top. Write the question and the figure you expect *before* the run. Afterwards write what came out, on which card and texts, and how long it took. Then put right every rule the result contradicts, the same day.

KL is in nats a place, from the original to the quant, weights alone rounded. Brackets hold 95 % when whole texts are drawn anew, in pairs where two quants are compared. One run each. All figures are MEASURED unless marked. "Its own answers" were written by the original, unless a trial names another writer.

| Set | Model | Learnt from | Judged on |
|---|---|---|---|
| **A** | Qwen3-0.6B, dense, RTX 3090 | 112,897 places: prose, law, code, 15 of its own answers | 121 texts of other collections, 122,039 places, 25 of them its own answers |
| **B** | tinymoe2m, experts, processor | 96 texts, 49,152 places: prose, law, code | 96 others, 49,152 places |
| **C** | Muse Glimmer 1.5 30B, dense, RTX 3090 | see each trial | public: 72 texts, 147,456 places. Full: 63 of its own answers besides, 237,033 places |
| **D** | Qwen3-0.6B with a head of its own, RTX 3090 | 101,798 places, 10 % its own answers, or 132,830, 31 % | 112 texts of the same collections as A's, 112,848 places, 16 of them its own answers |
| **E** | Qwen4-35B-A3B, experts, RTX 3090 | see each trial | 144 public texts, 294,912 places: law, prose, code |

## T61. Does twice the text bring the experts more?
- **Expected:** yes. One expert of T54 read ten places for each of its columns, where 35 is our rule.
- **Found,** E's model, all 40 layers of experts from 730 texts for 375: 480 public for 240, 250 of RadixArk's own answers for 135. The rest as before: a quarter off, a rare expert borrows up to 4,096 places. On the 72 texts it was chosen by −3.1 % (−5.2 to −1.2). On 136 others, both beside RadixArk's 0.0483: the first 0.0433, −10.4 % (−12.1 to −8.9), this one 0.0417, **−13.8 %** (−15.4 to −12.0), closer in all eight kinds; court opinions −13.3 %, tool calls −29.6 %.
- **So:** at the same trust twice the text brings 3 to 5 %, here as in a dense 30B (T56). The squares add up, so a second set of texts can follow later, on another machine.

## T60. More room than four bits: where do the bytes go?
- **Expected:** NVFP4 for the three tenths of the weights that count least, 16 bits for the rest: two 32 GB cards, four million tokens of chats beside it.
- **Found,** C, full set, 135 texts, RTX 3090. NVFP4 is the closest of ours, 8 bits are plain: 128 weights a scale, the largest over 127, no texts.

| In 16 bits | In 8 | In NVFP4 | GB without word table and picture reader | KL | Same first word |
|---|---|---|---|---|---|
| all | | | 53.0 | 0 | 100 % |
| all but the MLPs | MLPs | | **32.6** | **0.00025** | **99.5 %** |
| table, attention | MLPs, head | | | 0.00026 | 99.5 % |
| head and table | every layer | | | 0.00047 | 99.3 % |
| all but the table | | table | | 0.00062 | 99.3 % |
| all but the head | | head | | 0.00102 | 98.9 % |
| attention | MLPs | head, table | | 0.00181 | 98.6 % |
| seven tenths of the weights, head, table | | three tenths, 65 of 416 matrices | 42.2 | 0.00446 | 98.0 % |
| | | all | 14.9 | 0.02121 | 95.5 % |

An engine that holds 16-bit weights in 12 bits a value needs 40, 29.7 and 32.7 GB for the first, the second and the mixed one.

- On 139 texts that nothing was chosen by: 0.00024, 99.5 %; with the chats' keys and values in 8 bits besides 0.00028, 99.5 %. The maker's NVFP4 0.03360, 94.3 %.
- **So:** eight bits everywhere come before four bits anywhere, and no text is needed for them. One head in four bits costs four times what all MLPs in eight do. In four bits it is cheap only beside much that is dearer (T15).

## T59. Does the judge lean toward the quant whose words it reads?
- **Expected:** in KL no more than 3 points; in loss yes, each quant below the original on its own words. Asked because of T54.
- **Found,** A's model, RTX 3090. The same 96 questions answered by the original, by the best other of T38, and by one of ours in NVFP4 and INT8, 45,000 places each; both quants judged on all three.

| Who wrote | KL: the other's | Ours | Ours against it | Loss over the original's: the other's | Ours |
|---|---|---|---|---|---|
| The original | 0.1091 | 0.0367 | −66.4 % (−67.7 to −65.1) | +0.106 | +0.042 |
| The other quant | 0.1087 | 0.0358 | −67.1 % (−68.3 to −65.8) | **−0.064** | +0.026 |
| Ours | 0.1095 | 0.0367 | −66.5 % (−67.5 to −65.4) | +0.093 | **−0.016** |

- **So:** KL can be judged on anybody's words. The loss on the real next word cannot: a quant that lies below the original there has read itself. Take that loss on public text, or on answers that the original wrote.

## T58. Is another's rounding of the 30B closer than the maker's quant?
- **Expected:** no figure of ours. [Its page](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-NVFP4) says 29 % closer: 159 windows of 512 tokens from WikiText-2, chats and held-out text (UPSTREAM).
- **Found,** C, full set, 135 texts, RTX 3090. Xylolabs' NVFP4, 21.45 GB for the maker's 17.40: rounded from the original, not by the plain rule (`others same`). KL 0.0312 for 0.0333, **−6.2 %** (−9.6 to −2.9): public text −14.1 % (−18.7 to −9.3), **the model's own answers +9.2 %** (+5.4 to +13.8). Ours of T55 is 27.0 % closer than it (24.6 to 29.3).

| | Xylolabs' against the maker's | Against plain: Xylolabs' | The maker's | Ours, T55 |
|---|---|---|---|---|
| Prose | −32.3 % | −49.5 % | −25.4 % | −48.9 % |
| Law | −12.4 % | −32.1 % | −22.5 % | −49.3 % |
| Code | −0.8 %, level | −21.5 % | −20.8 % | −43.2 % |
| Its own chat | +2.2 %, level | −43.6 % | −44.8 % | −63.2 % |
| Its own answers on law | +5.8 % | −42.2 % | −45.4 % | −62.9 % |
| Its own code | +22.3 % | −42.0 % | −52.6 % | −66.6 % |
| Its own tool calls, 1,291 places | +27.9 % | −44.5 % | −56.6 % | −73.5 % |
| Its own reasoning | +33.9 % | −45.6 % | −59.4 % | −67.6 % |

- **On 139 other texts the same:** −7.1 % (−10.2 to −3.9), public text −14.8 %, own answers +7.0 %, reasoning and code +22.4 % each, tool calls +33.1 %.
- **Why farther on its own answers?** Not because it did badly there: it took more off plain than in law or code. The maker's retraining gained most there (T14).
- **Its page is right for what it measured:** −33.6 % on WikiText-2, −32.3 % here in prose. It has no figure for reasoning, code or tool calls.
- **So:** judge by kind, and put every quant that claims to be close before the same judge.

## T57. What if every direction of a square were trusted by itself?
- **Expected:** at least 5 % better on other texts than the quarter off (T51), or it is dropped. C, layers 4, 32 and 48, tight form: the directions of 286 texts, each trusted as far as 359 others bear it out.
- **Found:** priced by those 359, 4.1 % less with the columns so treated, 6.2 % with the rows as well: 0.00143 nats a place for 0.00152. **At most,** for what a direction is worth and the price come from the same texts. The directions of 6,656 columns take a second, those of 19,968 take 18 (V100). Not judged.
- **Where the truth is known:** three made-up squares of 512 columns. How far the damped inverse is from the true one, in the middle one:

| Places | As it is | Best shrinking | Directions, each by the other half | All directions, corrected rank by rank |
|---|---|---|---|---|
| 800 | 3.740 | 0.432 | 0.487 | 0.742 |
| 2,000 | 0.777 | 0.342 | 0.384 | 0.333 |
| 8,000 | 0.253 | 0.204 | 0.226 | 0.197 |

- With few places nothing beats shrinking. From 2,000 up the last way did, in all three, by 0 to 19 %, though the best shrinking had been picked by the truth, which nobody has.
- **So:** not worth it yet. The shrinking does most of it, in one number. A fair trial wants three sets of texts: two to learn from, one for the price.

## T56. Does twice the text bring more, once it is trusted less?
- **Expected:** yes, for what chance puts into a square falls with the number of texts. No figure at first; before the last run 0.0051.
- **Found at 30B: 5 % if the trust is left alone, nothing if it grows with the text.** C, thirteen layers, tight form, full set:

| Texts, places a column | Trust | Loud places at most (T37) | KL |
|---|---|---|---|
| 286 of T51, 26 | a quarter off, damping 0.05 | 0.1 | 0.00539 |
| 359 others, 31 | the same | 0.001 | 0.00536 |
| Both, 57 | 13 % off, 0.022: scaled to so much text | 0.1 | 0.00553 |
| The 359 and 367 more of their collections, 63 | a quarter off, 0.05 | 0.001 | **0.00511** |

- The last against the 359 **−4.8 %** (−7.0 to −2.7): public text −3.6 %, own answers −7.1 %. Against the third −7.7 % (−9.8 to −5.6), with 9 % more places and the lower limit. The third against the 286, limit alike, +2.6 % (+0.1 to +5.1): so the greater trust undid what the text brought.
- **Whose answers to learn from?** The maker's quant had written those among the 359, the original those among the 286. On new answers of the original the 359 came 4.0 % closer (0.2 to 7.8): no harm.
- **On small models as well,** the trust left alone; KL against the smaller set:

| Places a column | Damping 0.01 | 0.1 | A quarter off, 0.05 |
|---|---|---|---|
| A, 12 to 37 | −9.0 % (−11.4 to −6.7) | −3.1 % (−5.1 to −1.2) | −2.0 % (−3.9 to −0.1) |
| A, 37 to 132 | −3.5 % (−5.1 to −1.8) | −5.9 % (−8.4 to −3.5) | −5.3 % (−7.2 to −3.2) |
| B, 4 to 17 | −11.7 % (−14.9 to −8.8) | −10.9 % (−13.3 to −8.6) | −5.7 % (−7.8 to −3.4) |
| B, 17 to 70 | −7.0 % (−9.4 to −4.5) | −2.7 % (−5.2 to −0.2) | −7.4 % (−9.5 to −5.3) |

- **So:** few texts want less trust first. That costs nothing and brings most, 16 % at 30B (T51); twice the text on top 5 %. **Do not trust them more again by arithmetic** when they grow: on A 0.1 was still the best at 132 places. `gauge` measures it.
- **Open: how much less, with the lower limit on loud places.** Four layers rounded by the 359, priced by the 367, against a quarter off: nothing off level, a sixteenth −1.0 %, an eighth −1.3 %, a half +5.7 %. But both sets come from the same files, and such texts ask for too much trust (T53). Until texts of other collections have priced it, the quarter stays.

## T55. How far ahead of the maker's quant does less trust bring a 30B?
- **Expected,** C, all layers, both sides: 645 texts in place of 142, 57 places for each column of the widest matrix in place of 12, 359 of them from sixteen collections, fourteen of these new. What two columns seem to have in common shrunk by 13 %, damping 0.022: T51's quarter, scaled to so much text. Loud places limited to 0.1 (T37), tight form (T47). KL 0.020 on the full set.
- **Found:**

| All layers | Learnt from | Trust | KL | Against the maker's |
|---|---|---|---|---|
| The maker's own, retrained | | | 0.0333 | |
| Ours, the first (T32) | 142 texts | damping 0.01 | 0.0276 | −17 % (−19 to −15) |
| **Ours, tight form** | 645 texts | 13 % off, damping 0.022 | **0.0228** | **−31.6 %** (−33.3 to −29.7) |

- On public text and on its own answers alike, in each of eight kinds, by 20 to 39 %. Against the first quant −17.4 % (−19.2 to −15.5); tool calls alone, 1,291 places, 11 % farther. The forecast was too good by an eighth.
- **By heart it knows less:** 1.7 where the first had 2.8 (T50). On the 48 texts that both learnt from it is **34.5 % farther** than the first (29.2 to 39.5). Whoever had judged on those would have kept the wrong one.
- **So:** the lead over the maker's quant went from 17 to 32 %, in the same bytes and in the form that a V100 reads faster: 23.4 ms a word in place of 26.1 on our engine, one chat, one card at 185 W. **The smaller trust did it:** alone it had brought 15.8 % on thirteen layers (T51). The further texts brought nothing, for they were trusted more again (T56). From 1,459 texts, a quarter off, it is being made once more.

## T54. Do our experts win on texts of sources they never read?
- **Expected:** no figure was written. The first judge had drawn its texts from the very files the experts learnt from, 14 of them the same. A second was made before the first was believed.
- **Found,** E, 72 texts of three other sources, 147,000 places: the experts rounded by both sides, columns damped 0.01, came to KL 0.0392, [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) to 0.0391: +0.3 % (−1.7 to +2.2). Law −3.5 % (−6.2 to −0.9), prose level, code +7.2 % (2.1 to 12.5). **No better.**
- **Why:** they had read 648,000 places. Of 256 experts 8 serve a word, so each saw 20,000, **ten for each of its columns.** That is where A knew its texts by heart (T51).
- **The same squares, trusted less:** a quarter off with damping 0.05 (T51), and 4,096 places borrowed from the layer's average in place of 256. KL 0.0354, **9.6 % closer than RadixArk's** (7.7 to 11.4): prose 8, law 12, code 8 %. Twelve minutes on four cards.
- **Once more, on texts that no trial had seen, and as the quant goes out:** our experts in RadixArk's file. 72 other texts and 200 answers that RadixArk's quant had given, 243,000 places. KL 0.0433, RadixArk's 0.0483: **−10.4 %** (−12.1 to −8.9), public text −8.8 %, those answers −12.4 %, in each of eight kinds, by 8 to 21 %.
- **Experts alone had flattered us:** −11.6 %. Until then all else beside ours was the original's, while RadixArk's file has the table of word groups in eight bits. That costs 1.3 % (0.4 to 2.3). Trusted as at first the experts so judged had 0.0473, −2.2 %.
- **The loss on the real next word:** on public text ours is 0.0025 below RadixArk's (0.0007 to 0.0044), and that one counts. Over all it is 0.0139 above (0.0090 to 0.0195), every bit of it on those answers. There the next word is RadixArk's own choice: its loss lies 0.034 *below the original's* (0.027 to 0.042), ours 0.005 above. KL does not lean so (T59).
- **Which of the two did it?** Most likely the quarter. On B, 0, 1,024 and 4,096 borrowed in place of 256, for experts with 4, 17 and 70 places a column: between −3.6 and +3.4 %, in no order. Expected were 2 to 5 % from more borrowed at 4 places. Three of the nine had borders clear of zero all the same: these count the luck of the texts, not that of the rounding.
- **So:** count the text by what one expert reads; `prices` and `rehearse` say it. 35 places a column were 2.3 million here (ESTIMATE, 35 × 2,048 × 256 / 8). With less, trust it less. A judge from the sources learnt from would have hidden all this. Judge the file that goes out, whole.
- **A second published quant,** [AdrienBrault's](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6), as large, its scales searched without texts: KL 0.0487, level with RadixArk's (+0.7 %, −0.8 to +2.4). Ours is 11.1 % closer (9.3 to 12.8). Its page has it 38 % closer than RadixArk's (UPSTREAM), for there RadixArk's runs with its activations rounded too.

## T53. Can the gauge tell how far few texts may be trusted?
- **Expected:** by eight texts kept out of those learnt from, damping 0.1 and the quarter off (T51) 4 to 9 % under 0.01 at 12 places a column on A, 0 to 3 % at 37, within 5 % of the judge.
- **Found:** not by such texts. They come from the very collections that were learnt. By eight texts of other collections, yes. Change of KL against damping 0.01, both sides; foretold from four layers, on C from the thirteen:

| Places a column | Way | Judge | Eight others, same collections | Eight of other collections |
|---|---|---|---|---|
| A, 12 | 0.1 | −5.9 % | −2.0 % | −4.9 % |
| | a quarter off, 0.05 | −5.4 % | **+0.8 %** | −5.0 % |
| | 1 | −3.5 % | **+6.2 %** | −2.6 % |
| A, 37 | 0.1 | +0.2 % | −0.6 % | −2.4 % |
| | a quarter off, 0.05 | +1.9 % | +4.3 % | −0.8 % |
| B, 17 an expert | 0.1 | −1.5 % | | −0.2 % |
| | a quarter off, 0.05 | +5.4 % | | +2.0 % |
| | 1 | +11.8 % | | +8.3 % |
| C, 26, thirteen layers | a quarter off, 0.05 | −15.8 % | | −16.2 %, by 359 texts |

- On B with 4 and 70 places it was 1 to 5 % off; 24 texts foretold no better than eight.
- **Where it matters most it was right to half a percent:** on C four quants in the judge's order and distance, 0.836, 0.834, 0.833 and 0.837 of what 359 other texts foretold. By their own squares the closest of the four came last. Later five of its quants (T51, T56), four layers, priced by 367 texts that none had learnt from, though three knew their collections: 3.4, 6.9, 15.2 and 22.3 % above the best. The judge: 5.0, 8.4, 18.1 and 25.5 %. The same order, a little too mild.
- **Is that factor one for every quant of a model?** On the small ones within 3 to 8 %: on A 11.2 to 11.8 for seven quants, four of 28 layers priced, on B 1.24 to 1.33 for twelve, whose KL ran from 0.079 to 0.100. Less trust has the higher factor, so it looks a little better than it is. Another model or other texts, another factor: it ranks ways, and foretells KL only once one quant has been judged.
- **Which texts stand for which kind?** On A with 12 places, four texts of one collection alone beside the judge's word for that kind; change for 0.1, the quarter and 1:

| Kind | Judge | Closest | Others |
|---|---|---|---|
| Prose | −3, −1, +7 % | News −3, −2, 0 % | Web crawl −14, −12, −16 % |
| Law | −5, 0, +2 % | Debates −5, −4, −1 % | |
| Code | −9, −12, −14 % | Stack Exchange −9, −11, −12 % | Web pages −7, −8, −8 %; GitHub −8, −12, −11 %; Python proposals −3, −7, −6 % |

- **So:** the gauge's texts are a split of their own, `aside`: four each of news, debates and Stack Exchange, which nothing else uses. T33 had had such texts, an encyclopaedia and chats; the tool had then taken its eight out of those learnt from. By the twelve: −7, −8 and −7 % at 12 places, where the judge says −6, −5 and −4; −4 and −3 % at 37, where it says 0 and +2. Less trust looks somewhat better than it is, by less than the 5 % that the gauge asks for: it kept damping 0.1 both times, as the judge would.

## T52. Is it the texts that are learnt by heart, or their collections?
- **Expected:** on A with 37 places a column four fifths lie in the texts: of 1.5 by heart 1.4 would show on new texts of the same collections as well. As many texts from sixteen collections as from three bring both sides 3 to 8 % closer; with the share of each kind kept, 2 to 4 %.
- **Found,** A, both sides: what is left of plain's KL on public text, prose, law and code weighed alike.

| Places a column | Texts learnt from | New, same three collections | New, other collections |
|---|---|---|---|
| 12 | 0.24 (0.23 to 0.25) | 0.33 (0.32 to 0.35) | 0.43 (0.41 to 0.45) |
| 37 | 0.25 (0.24 to 0.26) | 0.31 (0.30 to 0.33) | 0.39 (0.38 to 0.40) |
| 132 | 0.26 (0.25 to 0.28) | 0.28 (0.27 to 0.29) | 0.37 (0.36 to 0.38) |

- More text of the same kind closes the first gap, not the second.
- **Sixteen collections, as many texts,** 111, the same 15 own answers. First with a share for each collection: +1.8 % (−0.6 to +4.3); prose −7 %, own answers −6 %, but **code +11 %** (7 to 15), for it had 12 texts, not 32. Then with the share of each kind kept: −1.1 % (−2.6 to +0.4), and with columns damped 0.1 −2.6 % (−4.8 to −0.3).
- **So:** half lies in the texts, and more of them cure it. The other half lies in the collections, and more of those cure little of it. What decides is how much of a kind was learnt from. `fetch` shares the texts of a kind among its collections: thirteen to learn from now, three others for the gauge (T53). From that list KL 0.0581, **3.6 % closer than from three** (1.7 to 5.3), in every kind. A list without web pages left code 6 % farther (0.3 to 12.5).

## T51. What helps when the texts are few?
- **Expected:** on A with a third of its texts, 12 places for each column of the widest matrix as at 30B, 2 or more by heart. The rule of [KLDQ v4](research.md#against-learning-by-heart-kldq-v4), a quarter off all beside the diagonal and damping 0.05, 5 to 10 % closer than damping 0.01; damping 0.1 alone 2 to 6 %; 1 level. With all texts the rule 0 to 4 % closer. On B damping 0.1 5 to 10 % closer with 6 texts, 2 to 5 % with 24, level with 96.
- **Found,** both sides, rows damped 1: KL on new texts with the columns damped 0.01, by heart in brackets, and what other settings change.

| Places a column | 0.01 | 0.1 | A quarter off, 0.05 | 1 |
|---|---|---|---|---|
| A, 12 | 0.0661 (1.8) | **−5.9 %** (−7.9 to −4.0) | −5.4 % (−8.0 to −2.9) | −3.5 % (−7.1 to −0.1) |
| A, 37 | 0.0602 (1.5) | +0.2 % (−1.4 to +1.8) | +1.9 % (+0.2 to +3.8) | |
| A, 132 | 0.0581 (1.4) | **−2.3 %** (−4.0 to −0.6) | +0.1 % (−2.0 to +2.3) | |
| B, 4 an expert | 0.0968 (1.7) | −2.3 % (−4.8 to +0.4) | −1.4 % (−4.0 to +1.3) | +3.7 % (+0.4 to +7.0) |
| B, 17 | 0.0854 (1.3) | −1.5 % (−3.9 to +1.1) | +5.4 % (+2.8 to +8.1) | +11.8 % (+8.9 to +15.1) |
| B, 70 | 0.0795 (1.1) | +3.0 % (−0.3 to +6.3) | +4.9 % (+2.0 to +8.0) | +13.7 % (+9.9 to +17.6) |
| C, 26, thirteen layers | 0.0060; tight form 0.0064 | **−6.4 %** (−8.4 to −4.4) | tight form **−15.8 %** (−17.7 to −13.8) | |

- C learnt from 286 texts, 528,000 places. The quarter off helped in all eight kinds, and more than paid for the tight form (T47): 10.6 % under the ordinary one without it.
- **The small models foretold the damping, not the quarter.** Where C gained by it, priced by 359 other texts: down projections −22 %, gate and up −16 %, Q, K and V −12 to −13 %, O −8 %. Few places a column do not explain it: gate and up have 79 there. Likely a few loud places rule its squares, so that 286 texts count for fewer (T37). Not tested.
- **How strong hardly matters there.** By the squares of 359 other texts, four layers: a quarter off −17 %, half off −16 %, a quarter off with damping 0.3 −17 %. The rows trusted less as well: nothing, or worse.
- On the texts learnt from 0.01 looks best or level every time, by up to 30 %: who looks only there never finds this.
- **So:** damp the columns by 0.1: clear gains on A and C, no clear loss. `make` does so from here on, 0.01 before. The quarter off is worth far more at 30B and costs 5 % on B: `gauge` tells which a model wants (T53).

## T50. How much does a quant know by heart?
- **Expected:** on A both sides leave 0.25 to 0.30 of plain's KL on the texts they learnt from, 0.38 on new ones. Less by heart than at 30B, which was judged first: it had seen 12 places for each column of its widest matrix, A 37.
- **Found,** KL against plain on A, against the maker's quant on C (48 of the texts it learnt from, 79,298 places). By heart: what is left on new texts over what is left on those learnt from.

| | Texts learnt from | New texts | By heart |
|---|---|---|---|
| A, scales searched | −41 % | −41 % | 1.0 |
| A, one side | −71 % | −57 % | 1.5 |
| A, both sides | −75 % | −62 % | 1.5 |
| C, both sides, against the maker's | −71 % (−73 to −68) | −17 % (−19 to −15) | 2.8 |

C by kind, KL in thousandths, ours and the maker's:

| | Texts learnt from | New texts | By heart |
|---|---|---|---|
| Law | 7.7 and 55.2 | 35.2 and 42.2 | 6.0 |
| Prose | 10.8 and 28.2 | 25.4 and 29.4 | 2.3 |
| Code | 9.4 and 24.7 | 30.6 and 34.8 | 2.3 |
| Its own chat | 14.3 and 42.9 | 32.8 and 45.2 | 2.2 |
| Its own reasoning | 9.1 and 19.8 | 9.4 and 11.5 | 1.8 |

- **So:** passing errors on learns its texts by heart, a search does not. **Whatever is measured on the texts learnt from flatters:** the foretold cost, more passes (T35), weak damping (F4). `trials` now judges every quant on both and sets the two figures side by side; only the one on new texts counts.

## T49. How many rows may be rounded at once?
- **Expected:** beside a 64th of a matrix's rows, the rule of `make`, one row at a time takes 1 to 2 % off the foretold cost, twice as many rows add 1.6 % and four times as many 7 % (an earlier run on six of Qwen4's experts, made-up squares). In KL one row at a time does not show. A, both sides, every fourth layer (T46), RTX 3090.
- **Found:**

| Rows at once | Foretold cost | Worst of 49 matrices | KL, against 0.0183 |
|---|---|---|---|
| One | −2.0 % | | +1.6 % (−1.7 to +4.9), in 152 s instead of 10 to 32 |
| Twice as many | +2.3 % | +28 % | +2.3 % (−0.5 to +5.3) |
| Four times | +8.9 % | +177 % | **+7.0 %** (3.3 to 11.1) |

- **So:** a 64th stays. Finer gains nothing that shows, coarser loses.

## T48. Do weights published in BF16 need sixteen bits?
- **Expected:** not written. All 4.5 GB of Qwen4-35B-A3B's matrices beside its experts, in twelve bits with one power of two a matrix: the sign, four bits of exponent, seven behind the point.
- **Found:** 99.82 to 99.95 % of a kind's weights come back exactly. The error of the others lies at least 126 dB below the weights, 113 in the worst matrix.
- **So:** what is left alone can be read in three quarters of its bytes. It needs a reader of its own; ours is not in service yet.

## T47. What do scales that the codes tell cost in KL?
- **Expected:** −2 to +5 % against free scales. The squares foretold −2 %; by T18 the form makes 7 to 12 % more error, and three more passes took 5 to 9 % off the foretold cost. C full, every fourth layer rounded (T46), the same squares, RTX 3090.
- **Found:** with the passes +7.9 % (5.7 to 10.2). **The form alone, in one pass, +6.2 %** (4.0 to 8.4): public text +7.8 %, own answers +3.1 % (−0.1 to +6.3). Loss level.
- **So:** a V100 reads such matrices 11 to 13 % faster (T19), and the quant is 6 % farther. Take it where speed was ordered, and say what it cost. The passes only did harm (T35).

## T46. Do two rules keep their distance when only every fourth layer is rounded?
- **Expected:** yes, both sides about 11 % closer than one, as on the whole model. A, one side beside both, the other 21 layers exact.
- **Found:** −11.7 % (−14.1 to −9.3), on the whole model −10.9 % (−12.2 to −9.4). KL 0.0208 and 0.0183, near a third of the whole. Two minutes.
- **So:** on a large model two recipes can be told apart for a quarter of the rounding (T32 did so at 30B). The judge still walks every layer.

## T45. What do school sums tell?
- **Expected:** not written. All 1,319 questions of GSM8K's test through vLLM 0.21, RTX 3090, thinking off, each word the likeliest, 2 to 3 minutes a server. The question was put in two wordings that differ by one word and a full stop, in the first to 32 chats at a time, in the second to 16 and to each server twice.
- **Found,** right answers:

| | KL | First wording | Second |
|---|---|---|---|
| The original | 0 | 733 | 750, 739 |
| Both sides, head and dearest in INT8, +10 % (T42) | 0.029 | 681 | 694, 700 |
| The same, +3 % (T36, INT8) | 0.047 | | 661, 662 |
| T38's best other | 0.102 | 629 | 663, 656 |

- The +10 % quant beats the best other in both wordings (by chance 5 times in 1,000, and 2 in 100). The +3 % one does not, at half the KL. The original is ahead of all.
- The same server gave up to 11 more or fewer the second time: chats that run together are added up in another order. The other wording gave the best other 30 more. From another draw of the texts a second +10 % quant got 691 and a second +3 % one 687, the best other 664, the original 740.
- **So:** sums show what a quant costs, and tell two quants apart only when one is about three times closer: twenty more or fewer are chance. Ask all 1,319, and both servers in the same words. KL ranks, sums are for the reader.

## T44. Do tuned norms help a model rounded by both sides?
- **Expected:** not written; others gained 0.7 to 7.6 % of perplexity after one side (T17). C full, the quant of T32.
- **Found:** 34 steps against the original's answers on the texts it was rounded by, 20 minutes on four V100. The norms moved by 0.7 %, at most 2.9 %. KL **−0.6 %** (−1.0 to −0.2): public text level, own answers −1.1 % (−1.6 to −0.6).
- **So:** leave the norms alone.

## T43. In a model of experts, what does the rest cost?
- **Expected:** all but the experts in 8 bits over RadixArk's published experts: 0.0326, the errors added like the sides of a right angle, √(0.0304² + 0.0117²). For single kinds no figure was written. Set E.
- **Found,** one kind rounded, all else exact. NVFP4 with searched scales, 8 bits with a scale for 128 weights:

| Rounded | GB read a word in 16 bits | KL |
|---|---|---|
| Experts, plain NVFP4 | 0.57 so rounded | 0.0362 |
| Experts, [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), its file whole | 0.57 so rounded | 0.0304 |
| Projections of attention and state layers, NVFP4 | 2.58 | 0.0425 |
| Head, NVFP4 | 1.02 | 0.0119 |
| Mixers of its hyper-connections, NVFP4 | 0.68 | 0.0616 |
| Shared experts, NVFP4 | 0.25 | 0.0154 |
| All but the experts, 8 bits | 4.63 | 0.0117 |
| The same, over RadixArk's experts | 5.20 with them | 0.0313 |

- That last is 2.9 % farther than RadixArk's file (2.0 to 3.9), and a word reads about 2.9 GB for 5.2 (ESTIMATE, half of 4.63 and 0.57). Its file has the table of word groups in FP8, every other row in 16 bits. That table costs 1.3 % (T54), so the true figure is about 4 % (ESTIMATE).
- Small parts do not add: the large matrices in 8 bits 0.0110, the small ones 0.0094, both 0.0117.
- **Floor:** the original with its factors in FP16, as engines compute, is 0.0045 from itself in FP32 (0.0040 to 0.0052), with the same first word in 97.9 %. For the quant in 8 bits both ways of judging agree (−0.2 %, −0.9 to +0.5).
- **The engine says what the judge says:** on four V100, with the published experts, 0.0304 to 0.0305 for the judge's 0.0304.
- **So:** nine tenths of what a word reads there are not experts, and RadixArk's NVFP4 leaves them in 16 bits. Give them 8. In four, a byte saved there costs 20 to 160 times what it costs in an expert (ESTIMATE, KL over the bytes in 16 bits, experts 64.4 GB). Not timed yet.

## T42. How far does it pay to spend more bytes?
- **Expected:** 3 % more −15 to −28 %, 6 % another −8 to −18 %. Set D, both sides, INT8 beside NVFP4 where the prices say, head in INT8.
- **Found:**

| | GB | GB read a word | KL | Writing, one chat, against T38's best other |
|---|---|---|---|---|
| NVFP4 alone, head in 16 bits | 0.870 | 0.559 | 0.0620 | |
| +3 % | 0.741 | 0.430 | 0.0471, −24 % | +7.0 % (6.9 to 7.4) |
| +6 % | 0.767 | 0.456 | 0.0398, −36 % | +7.0 % |
| +10 % | 0.802 | 0.491 | 0.0291, −53 % | +7.1 % (7.0 to 7.2) |

- In school sums only the last step showed (T45).
- Made again by another agent from another draw of the texts, +10 % came to 0.0362 where the best other has 0.1198, 70 % closer, and wrote 7.6 % faster in one chat, 5.4 to 5.6 % in sixteen.
- On A 3 % more in INT8 took 21 % off (20 to 22), as FP8 took 23 % (T36).
- **So:** each step paid, and none showed in the speed of this small model on an RTX 3090. Where every byte is read for every word it will: go on as long as the engine is no slower than the best other.

## T41. Do more of the model's own answers help?
- **Expected:** 0 to −4 % over all, −3 to −10 % on its own answers. Set D, both sides, the same public texts; its own words 10 % of the places, or 31 %.
- **Found:** level over all. Own answers **−10.8 %** (−14.1 to −7.7), code **+4.9 %** (+2.2 to +8.0).
- **So:** give it a quarter, more for a model that mostly talks. `texts fetch` now brings the questions for it.

## T40. Does an engine read INT8 and a rounded head beside NVFP4 on a card without FP8?
- **Expected:** by its source, yes, in the form of llm-compressor. **Found:** vLLM 0.21 loads it on an RTX 3090 and answers. Loss on A's texts 2.1998, by our judge 2.1996; NVFP4 alone in that form 2.1730 and 2.1727. A second writer of the same form, made apart from ours, loaded as well.
- **So:** `checkpoint --as compressed-tensors`. Model Optimizer's form with FP8 is refused on that card.

## T39. What does a head in INT8 cost, and what does it buy?
- **Expected:** KL 0 to 4 % more: the head is priced at 0.0024 nats in FP8. For the speed no figure was written. Set A, the head untied from the table of words, both sides.
- **Found:** KL 0.0603 for 0.0602, +0.2 % (0.2 to 0.3); loss the same to the third place. The model reads 0.404 GB for each word instead of 0.559. Its file grows from 0.559 to 0.715 GB, for its table of words had served as the head; one with a head of its own shrinks. vLLM 0.21, RTX 3090 with nobody else computing, five laps in turn: one chat 545 words a second for 510, **+6.8 %** (6.5 to 7.0), sixteen +5.0 % (4.5 to 5.6), reading level. On the same card full of other work it was +13 % (7 to 25) and +1 % (−15 to +16).
- **So:** round the head. In so small a model most of the time is not reading: 28 % fewer bytes gave 7 % more speed. Time only on a quiet card.

## T38. By which rule are published quants rounded?
- **Expected:** the plain one, as in T23. **Found:** `others same` on seven NVFP4 quants of Qwen3-0.6B, four matrices each. Six have 96 to 100 % of their codes and 99 to 100 % of their scales from plain rounding, one of them made by AutoRound. [The seventh](https://huggingface.co/Xylolabs/Qwen3-0.6B-NVFP4), changed this week, has 73 and 42 %; its card says GPTQ. Searched scales of ours have 66 and 31 %, both sides 58 and 30 %.
- By the judge the seventh is the best of them and 69 % farther than our both sides on A (63 to 75), on every kind of text; on D ours is 39 % closer (37 to 42).
- **So:** most still take the plain rule. Look for the one that does not: it is the bar. 17 seconds a quant.

## T37. Should a place count for no more than it can really cost?
- **Expected:** on A half of the mass in 1 % of the places, one place over 10 % in a few matrices. A limit of 0.1 nats a place: 8 % less KL with rows damped 0.1, 2 % with rows damped 1, one side unchanged. B: under 1 %.
- **Found:** no place rules a matrix alone, the loudest holds 5.5 % on A and 1.1 % on B. But on A 0.1 % of the places, mostly the first word of each text, hold half of the mass of K and V. KL against no limit, on the usual texts and on 32 others:

| Limit, nats | A, both, rows 0.1 | A, both, rows 1 | A, one side | B, both, rows 0.1 | B, both, rows 1 | B, one side |
|---|---|---|---|---|---|---|
| 10 | −2.8, −1.5 % | +0.3, +4.2 % | +0.1, −0.6 % | −1.1, −9.0 % | −1.7, −0.9 % | 0.0, −0.6 % |
| 1 | −1.1, −1.5 % | +1.9, +1.4 % | −0.7, −1.7 % | −2.0, −6.0 % | −3.5, −0.2 % | 0.0, −1.2 % |
| **0.1** | **−7.2, −8.2 %** | −0.6, −3.8 % | −0.4, −6.5 % | −3.8, −5.8 % | +0.3, −2.7 % | −0.9, −0.1 % |
| 0.01 | −5.4, −3.1 % | +4.6, +12.4 % | +2.4, +1.9 % | −0.5, −2.2 % | +0.7, +2.0 % | −0.5, −4.6 % |

- **Against the usual setting** (no limit, rows 1) a limit of 0.1 with rows 0.1 gives −1.3 % (−3.2 to +0.6) and −3.2 % (−6.4 to +0.4) on A, −7.9 % (−10.5 to −5.4) and −5.6 % (−8.6 to −2.5) on B.
- **Later, at 30B,** four layers, learnt from 359 texts and priced by 286 others: a limit of 0.001 costs **8.2 % less** than one of 0.1, in all eight kinds of matrix, by 5 to 12 %; 0.01, tried on attention alone, 5.9 % less. One place had held 25 % of a query matrix's mass; in the square of the table of words, which had no limit yet, one of 600,000 ruled. `--most` now holds there too. **The judge does not show the 8 %:** the thirteen layers of T51 from those 359 texts under 0.001 came to KL 0.00536, level with the 286 others under 0.1 (−0.6 %, −3.3 to +2.2); public text +1.2 %, own answers −4.0 % (−7.8 to −0.2). Open: the two sets come from different collections, and the new ones, science and talk, may serve this judge less.
- **So:** a limit of 0.1 lets the rows be damped less. The usual setting stays until a model with a place that rules a matrix has been judged. 43 minutes, 30 quants, a busy card.

## T36. Do T23, T25 and T27 come out again, from one command?
- **Expected**, written into the list: searched −50 to −30 % against plain, one side −35 to −20 % and both sides −42 to −28 % against searched, a published quant +60 to +80 %; 3 % more bytes −30 to −20 % against both.
- **Found**, set A, squares from other draws of the words: −41.0, −27.5, −35.3, +69.5 and −23.2 %. KL 0.0931, 0.0675, 0.0602, 0.1577 and, with 0.896 GB for 0.870, 0.0462. Eleven minutes for the first six quants, with nobody at the keyboard.
- **So:** they do. Another draw moved one side's KL by 2 %, all others by less than 1.
- **By two processes on one card,** each with half of the texts and of the layers: both sides −34.4 % against searched, expected −37 to −33 %.

## T35. Does a second pass over all groups hold on real squares?
- **Expected:** 13 to 18 % off the foretold cost, as in T16. C, both sides, V100 32 GB.
- **Found:** it blew up. In layer 2's output projection the foretold cost rose a millionfold: rows that feel each other each mended the same error, all at once. Now changes made together stand only if together they keep half of what each promised. So mended, three more passes take 12 % off that matrix. Nats a place: plain 6.8e-3, searched 4.3e-3, one side 1.5e-4, both 1.3e-5, with the passes 1.15e-5.
- **On whole layers of C,** in the form of T47, three more passes took 7 % off the foretold cost, for six to nine times the time. **By the judge the quant was 1.6 % farther** (0.9 to 2.3), every fourth layer rounded (T46): they learn the texts by heart (T50).
- **So:** one pass, as `make` has it. Made-up squares had shown nothing of all this.

## T34. Does it pay to choose the damping matrix by matrix?
- **Expected:** 2.6 % less KL, by the squares of other texts. Set A, each matrix from whichever quant of T33 costs least there.
- **Found:** 0.7 % more (−0.9 to +2.1). **So:** no. One setting for the model.

## T33. Can the squares of other texts choose a setting?
- **Expected:** a better order than the tool's own forecast gave in T25. No figure was written.
- **Found**, set A: yes. Sixteen quants, priced by 32 other texts (32,768 places) in 54 s, come out in the judge's order: rank correlation 0.95, by their own texts 0.73. Eight texts do as well as 32. Against both sides with rows damped 1:

| | Judge | Eight other texts, 28 layers | Layers 3, 10, 17, 24 | Layers 0, 9, 18, 27 |
|---|---|---|---|---|
| Searched | +55 % | +52 % | +50 % | +43 % |
| One side | +12 % | +10 % | +12 % | +4 % |
| Rows damped 0.1 | +7 % | +2 % | +2 % | +2 % |
| Rows damped 10 | +3 % | +2 % | +5 % | −2 % |
| Columns 0.05, rows 1 | 0 % | −2 % | −3 % | 0 % |
| Columns 0.05, rows 0.1 | **+3 %** (1 to 6) | −2 % | −1 % | **−7 %** |

- **The trap:** the last layer is unlike all others. With it among the four, the forecast named a setting that the judge then found worse.
- **So:** `gauge` takes the middles of four equal parts of the model and eight texts kept aside. It is right within 5 %, and changes the usual setting only for more. One model; two more, and where those texts must come from, in T53.

## T32. Does rounding by both sides hold at 30B?
- **Expected:** both sides 0.019 on C full, one side 0.021; the maker's own has 0.0333, plain 0.0502. ESTIMATE: 0.38 and 0.42 of plain, as in T25 and T23. Harder on its own answers: there another maker's rounding only drew level with the maker's own (UPSTREAM, [F6](findings.md#findings)).
- **Found,** learnt from T30's texts, rows damped 1, 22 minutes on four V100: **0.0276**.

| Both sides against | All | Public text | Its own answers |
|---|---|---|---|
| Plain | −45 % (−47 to −43) | −34 % (−36 to −32) | −60 % (−62 to −58) |
| The maker's own, retrained | **−17 %** (−19 to −15) | −14 % (−17 to −12) | −23 % (−25 to −21) |

- Closer than the maker's in each of eight kinds of text. Loss level with it on public text (−0.0016 to +0.0030), 0.0039 lower on its own answers (0.0058 to 0.0020). With K and V exact, 0.7 % of the weights, 0.0262: another 5 %. One side is not judged.
- Farther than hoped: 0.55 of plain, not 0.38. The squares foretold 0.52 for plain, ten times what came: in the first twenty layers one to ten places of 290,000 rule them.
- **Every fourth layer rounded, the rest exact,** gave 0.0068, a quarter of the whole: enough to compare settings at this size. There three times the public text beside the same own answers, 528,000 places, with a limit of 0.1 (T37), took off **12 %** (14 to 10): public text 15 %, own answers 5 % (8 to 1); their share of the places had fallen from 37 to 16 %. More text or the limit? Not told apart.
- **So:** rounding the original can beat the maker's retraining, on its own answers most of all.

## T31. How much text do the rules need, and does the rows' damping depend on it?
- **Expected:** yes: the less text, the more damping. Set B, learnt from 6, 12, 24, 48 and 96 of its texts, 29 minutes in all.
- **Found:**

| Places | Searched | One side | Both, rows damped 0.01 | 0.1 | 1 | 10 |
|---|---|---|---|---|---|---|
| 3,072 | 0.163 | 0.120 | 0.107 | 0.100 | **0.097** | 0.105 |
| 6,144 | 0.162 | 0.111 | 0.091 | 0.091 | **0.088** | 0.100 |
| 12,288 | 0.162 | 0.104 | 0.085 | **0.084** | 0.086 | 0.096 |
| 24,576 | 0.161 | 0.106 | 0.085 | **0.082** | 0.083 | 0.095 |
| 49,152 | 0.164 | 0.102 | 0.080 | **0.080** | 0.082 | 0.094 |

- With the least text 1 beats 0.01 by 9 % (6 to 12), from 12,000 places on they are level (at most 4 % apart). The tool foretold the lightest damping as best every time, and its forecast was 3.1 times too low with the least text, 1.8 times with the most.
- **So:** 1 is safe with little text. With plenty for the size of the matrices, here at most 352 rows, try 0.1 beside it.

## T30. What do the prices of a 30B model take?
- **Expected:** 25 minutes on four V100 32 GB.
- **Found:** 34 minutes for 142 texts, 233,157 places, 37 % of them in its own answers; 21.8 GiB on a card, 167 GB of squares. These were stored as correlations in FP16, which pushed small eigenvalues below zero: 978 of 6,656 in one matrix. `make` then stopped at its first Cholesky factor. Of the 208 squares of layers 0 to 12, damped 0.01, 57 had one as they were, 136 with 0.5 % of each column's own energy added, 15 with 1 %. Layer 29 needed none. In layer 8 half of the eigenvalues of Q and K, reading side, lie below what has to be added; in its other 11 squares looked at the middle one lies above.
- **So:** store one triangle in FP32: the same room, no such noise. Factor the loudest layers before the long run, not after it.

## T29. Does an engine load what `checkpoint` writes?
- **Expected:** yes. **Found:** vLLM 0.21 loads it on an RTX 3090. Loss on A's texts 2.1800; our judge says 2.179 for the same quant, and both say 2.129 for the original.
- **So:** judge and file are confirmed from outside.

## T28. Is the damping of T25 right on texts it was not chosen on?
- **Expected:** both sides ahead of one. Qwen3-0.6B, 32 texts learnt (32,768 places), 32 judged (16,384), encyclopaedia and chats. 40 s to round, 20 s to judge.
- **Found:** plain 0.157, searched 0.087, one side 0.054, both sides 0.048: 11 % under one side (8 to 15).
- **So:** yes.

## T27. What do 3 % more bytes buy?
- **Expected:** KL 0.022 (tool). Set A, 0.900 GB in place of 0.870, FP8 where the prices say.
- **Found:** 0.045 (0.040 to 0.050), 26 % under both sides without it (25 to 27), every kind of text better. FP8 went to 24 of 196 matrices, 22 of them in layers 0 to 5 and the last, which hold half of the foretold cost.
- **So:** the best buy of all trials. Try it on every model whose reader takes FP8.

## T26. How much worse is MXFP4?
- **Expected:** 0.285 plain, 0.064 both sides (tool). **Found**, set A: 0.235 and 0.122. Twice NVFP4's 0.060, for 6 % fewer bits.
- **So:** one power of two for 32 weights costs more than rounding can bring back.

## T25. Why did the second side not pay in T23, and what damping does it need?
- **Expected:** the rows' square is less certain than the columns'. Set A, about 90 s a setting.
- **Found:** rows damped 0.01: 0.0709; 0.1: 0.0644; 1: **0.0604**; 10: 0.0623. One side: 0.0661. At 1 both sides beat one by 8.6 % (6.3 to 10.9), in every kind of text. The columns' damping made no difference: 0.001, 0.01 and 0.05 lie within 3 %.
- **The forecast failed:** by the squares they were rounded with, the four came out in exactly the opposite order (0.025, 0.026, 0.029, 0.034).

## T24. Does four times the text help?
- **Expected:** yes, the second side most. Set A, 406,785 places: more public text, the same 15 own answers. Prices 224 s.
- **Found:** one side 0.0660, no gain. Both sides, rows damped 1: 0.0582, 3.7 % less (1.2 to 6.0). Law and code gained 5 to 7 %, but **its own answers got 6 % worse** (3 to 10).
- **So:** what counts is the share of texts like the work.

## T23. Does the order of the rules hold on a trained dense model?
- **Expected:** both sides best, as in T21. Tool: plain 0.154, searched 0.079, one 0.040, both 0.025.
- **Found**, set A: plain 0.158, searched 0.093, one side **0.066**, both sides 0.071 (rows damped 0.01), spoiled 0.174. Two published NVFP4 quants, by Model Optimizer and llm-compressor: 0.158 and 0.156. Prices 71 s and 2.4 GiB, rounding 8 to 42 s, judging 45 s a quant.
- **So:** published quants follow the plain rule and can be beaten by far. The second side needed T25.

## T22. What helps an expert that few places reach?
- **Expected:** mixing in its layer's average. Set B, both sides, rows damped 1, 256 places borrowed.
- **Found:** where the rest of the layer is well known, an expert with 2 to 128 places of its own gains 38 % (36 to 39), one with 115 to 1,477 gains 11 % (8 to 13), and 15 % with 1,024 borrowed. Learnt from 3 texts in all: 4 %. From one text of 128 places: **11 % worse** (9 to 13). With 12 texts or more it changes nothing. With rows damped 0.01 all gains were larger, for heavier damping does part of the same work: from one text KL fell from 0.349 to 0.208 by damping alone.
- **So:** borrow when the layer is well known and the expert is not.

## T21. Do the rules work on experts?
- **Expected:** tool: plain 0.177, searched 0.117, one 0.063, both 0.045. Seconds a step.
- **Found**, set B: plain 0.230, searched 0.164, one side 0.102, both sides 0.080 (0.082 with rows damped 1), spoiled 0.253. The same quant made twice gave 0.0795 and 0.0803.
- **So:** yes. One percent between two quants is noise.

## T20. A new model family: is our reading of it right?
- **Expected:** errors under 3 in 100,000. Qwen4-35B-A3B and a small random model of its kind.
- **Found:** the original judged against itself did *not* give 0. Two faults: the head was cast to FP16, and tied groups of the sparse-attention index came in another order than the maker's code gives, 3.9 % off in the worst score. After the repair 0. One full FP32 pass over 294,912 places: 333 s with the weights in RAM, over 600 s from a drive or the network.
- **So:** this check comes first. Look at the reader's answers, not at its code.

## T19. Are the readers of the tighter forms of T18 faster?
- **Expected**, written before any time was taken: gate and up projections 6 to 7 % faster with today's bytes in whole lines, 12 % with scales in four bits, 14 to 17 % with scales told by the codes.
- **Found**, V100 SXM2 32 GB at 185 W, one layer of the 30B model, 1 and 8 rows, medians of 9 and 15 laps by turns: whole lines 0 to 1 % faster, scales in four bits (4.25 bits a weight) 3 to 5 %, told by the codes (4.0) 11 to 13 %, forms in between lie in between. Every result right to the last bit in 600 cases; readers broken on purpose were caught.
- **So:** the gain is smaller than foretold and the reason was wrong. On this card time follows bytes, 5.6 and 11.1 % here. How they are loaded brings nothing.

## T18. What does a promise about the scales cost?
- **Expected:** little. Muse's original weights, up to 41 matrices, plain squared error beside free scales. Seconds on an RTX 3090.
- **Found:** four even sums of codes that hide the scale: +24 % with one base a row, +18 % with one for eight groups. A base plus four bits worked out from the codes: +12 to 15 %, K and V of the last layer 19 and 31; with a base for eight groups +7 to 10 %. Each bit stored after all takes some off: +7.5, +3.9, +1.5 % and, with all four stored behind one base a row, +0.3 % (middle of 19 matrices); there K and V of the last layer lose up to 37 %.
- **So:** the first form had a finished reader before this was asked. It was dropped. Ask it first. What the best of the rest costs in KL: T47.

## T17. Do tuned norms help after rounding?
- **Expected:** a few percent. UPSTREAM (GPTQModel, pull request 3255): perplexity on C4 7.6 % lower on Qwen3-0.6B, 0.7 % on TinyLlama. Here a small random model, so only a test of the program.
- **Found:** KL 9 % less on other texts, 16 % on those it was tuned on. **So:** it tests the program only. A trained model: T44.

## T16. Can made-up squares foretell the gain of both sides?
- **Found:** on a 4,096 × 6,656 matrix with made-up squares both sides left 1.7 % of plain's cost. On set A 38 % was left. A second pass over all groups took 13 to 18 % off the same made-up cost; never judged on a model. Weights changed by a millionth scatter one matrix's cost by 0.1 to 1.4 %.
- **So:** made-up squares test the program, never the gain. Compare means of eight runs, not two single ones.

## T15. Which kind of matrix costs most?
- **Expected:** K and V stand out (three other makers). C public, each kind alone in NVFP4, scales searched by weight error. 3 to 5 minutes each.
- **Found:** gate and up 0.0147, down 0.0099, Q, gate and output 0.0097, K and V 0.0044 with 0.7 % of the weights, head 0.0015, table of words 0.0007. Sum 0.0408, all together 0.0380.
- **So:** kinds add up within 7 %. K and V are the cheapest to spare (T13). On set A up projections cost as much a byte as they do: price your own model.

## T14. How good is a maker's retrained quant on the model's own answers?
- **Expected:** not written. C full, 5 minutes a quant.
- **Found:** maker's 0.0333, plain 0.0502, spoiled 0.0555. Against plain the maker's is 23 % closer on public text (22 to 24) and **48 % closer on the model's own answers** (46 to 50).
- **So:** public text alone hides half of what retraining gave. T13 did just that.

## T13. Can searched scales reach the maker's retrained quant?
- **Expected:** not written. C public, scales searched by weight error.
- **Found:** plain 0.0460, searched 0.0380 (−17 %), with K and V exact 0.0347, maker's own 0.0355, spoiled 0.0513. The third beats the maker's by 2.3 % in KL (0.5 to 4.3), but its **loss on the real next word is 0.0073 worse** (0.0052 to 0.0096). Norm gains in BF16 cost 0.0001.
- **So:** level in one figure, behind in another, not tried on own answers. No claim.

## T12. Do prices foretell what a changed matrix does?
- **Expected:** within a few percent. Small random models of six families, each matrix changed a little.
- **Found:** 0.95 to 1.01 of the measured KL in one family, within 15 % on average over all, single matrices within a factor of two.
- **So:** right for small errors that did not use the prices themselves. See T25.

## T11. How far must the search for a scale go?
- **Expected:** down ten steps and one up. Random weights.
- **Found:** plain 20.4 dB, that window 21.3, nine steps up 21.8. A larger scale puts the largest weight on 3 or 4 instead of 6. Only trying every scale by brute force showed it.
- **So:** search from ten steps down to nine up.

## T10. Which way of rounding is worth building?
- **Expected:** a table of values without a lookup "comes free": its weight error is 14 % smaller. Qwen3-0.6B on a processor, 32 texts learnt, 32 judged, 13 ways, 63 minutes.
- **Found:** plain 0.163. Search by weight error 0.132, by what the column reads 0.096, by 16 × 16 products 0.089. Errors passed on with plain scales 0.090, with searched ones **0.061**. The free table: 9 % *worse* than NVFP4's values with search, 22 % worse with errors passed on. A symmetric table with a quarter less weight error: a tie (−3 to +4 %). Values with a signed scale: 0.051, 16 % less (13 to 19).
- **So:** search and passing on add up, neither replaces the other. Weight error may not choose between tables of values.

## T9. Was the maker's quant retrained, and what did that change?
- **Expected:** much. Muse's own NVFP4 beside the original, files only.
- **Found:** 97 to 99 % of its codes are plain rounding of the original. All 209 norms of the text model differ, none of the vision tower's 504 small weights does. Another maker's NVFP4 kept all 713.
- **So:** never mix its matrices with the original's norms. Look at the text model's norms: a sample over the whole file met the vision tower twice in three.

# Earlier builds

## T8. Nine bits on a small model (2026-12-26)
tinymoe2m, processor. 423 of 424 first choices kept, KL 0.0002. Two texts a kind: **inconclusive** by the rule written before. [Record](run.md#recorded-cpu-example).

## T7. Learned rounding of dense matrices at 8 and 9 bits (2026-12-26)
Output error of layer 8 fell from 19.6 to 15.4 and from 52.5 to 48.6 (units of 0.0001). In a replay of the whole model 142 of 5,124 first choices changed and two limits were passed. **So** a local gain is no proof. [Lessons](lessons.md).

## T6. The whole mix for eight cards (2026-12-26)
DeepSeek-V4.1-Flash-1214, 7,449 experts in the original four bits, 7,911 in EXL3 of about 2.4. KL 0.052 as mean of six kinds, code 0.136, reasoning 0.008; 79 texts, 142,214 places. One long text was 0.0022 farther than with an earlier version, so the rule written before said no. Released by a later decision. [Eight cards](eight-card.md).

## T5. What does a width cost? (2026-12-26)
Ten experts, squared error of gate and up / down against 3/3 bits: 2/2 3.9, 2/3 2.4, 3/4 0.61, 4/4 0.26.

## T4. On which rows should an expert be fitted? (2026-12-26)
Seven settings, 24 experts. Best: a quarter of the weight on rows routed to it, three quarters on all rows of the layer, damping 0.3. On unseen texts the error was 0.63 to 0.66 of another maker's at the same widths for law, 0.77 for science that was never fitted, 0.96 for reasoning.

## T3. Does keeping the most used experts exact bring the answers back? (2026-11-10)
DeepSeek-V4.1-Flash-1017, eight V100. 6,087 of 15,360 experts, chosen by use for each byte, carried 79 to 85 % of the routes in NVFP4; the rest stayed at about two bits. Against all in NVFP4: same next word 95.1 % (94.4 to 95.7), KL at least 0.079 (over the 20 likeliest words), exam score 83.6 against 83.8. **So** the rare fifth still costs. Later builds priced use times error (T6).

## T2. Can two scales become one without loss? (2026-11-09)
44,696,862,720 values of an NVFP4 file folded into MXFP4: every one the same. It works only because that file had been made from MXFP4.

## T1. A one-bit form without a lookup (2026-11-03)
Counted before building: 344 instructions for 360, 36 % more bytes; the bar was 20 % fewer. Stopped on paper.
