# The research this rests on

Ordered by how much each changes a quant. **Showed** is UPSTREAM: the authors' figure under their conditions. **Here** is MEASURED: what came of it in [our trials](trials.md). Every address was opened on 29 December 2026, and every figure read in the version named. KL is in nats a place, 0 is the original.

## Errors passed on: GPTQ
Elias Frantar and three others, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, 2022. [arXiv 2210.17323v2](https://arxiv.org/abs/2210.17323v2)

- **Showed:** later columns can make good the rounding error of earlier ones. 175 billion weights in about four GPU hours, at 3 or 4 bits.
- **Here:** on plain NVFP4 scales KL fell from 0.163 to 0.090, on searched scales to 0.061 (T10).
- **In:** `rounding.py`, rule `one`; `precision.py` for 2 to 9 bits.
- **Open it** before you touch the order of columns, the blocks or the damping.

## Scales by what the column reads: H-Scale
Hao Yu and three others, *H-Scale: Hessian-Guided Scale Refinement for NVFP4 Sub-Byte LLM Inference*, 2026. [arXiv 2608.28113v1](https://arxiv.org/abs/2608.28113v1)

- **Showed:** weights only, group scales chosen by the column's energy cut the output error by 32.5 %, by weight error alone 12.6 %. On Qwen3-30B-A3B-Thinking GPTQ's score rose from 80.01 to 81.22; the original has 81.06.
- **Here:** KL 41 % under plain, by weight error 19 % (T10). It adds to passing errors on (T21, T23).
- **In:** `fourbit.py`, rule `searched`.
- **Open it** for a form with another block or another scale type. [ScaleSweep](https://arxiv.org/abs/2606.07618v1) (Li Lin and Xiaojun Wan, 2026) proves which scales can win at all. Our own window was first too narrow, and trying every scale showed it (T11).

## The other side, and a price in KL: YAQA
Albert Tseng and two others, *Model-Preserving Adaptive Rounding*, 2025. [arXiv 2505.22988v3](https://arxiv.org/abs/2505.22988v3)

- **Showed:** curvature of the whole model's KL on both sides of a matrix. Llama-3.1-8B-Instruct, 4-bit integers with one scale for 32: 0.033 by GPTQ, 0.021 to 0.025 by both sides. Gemma 3 12B: 0.056 at 4 bits, where Google's trained quant has 0.089 at 4.5.
- **Here:** both sides 9 % under one side, 11 % on texts that had no part in the choice (T25, T28). **Only with the rows damped by 1.** The authors need about 0.0001, but read 2,000 to 64,000 sequences; we read about a hundred.
- **In:** `prices.py`, and `rounding.py`, rule `both`.
- **Open it** before you change what `prices` catches, or when you have thousands of texts: then try less damping.

## Against learning by heart: KLDQ v4
Akahsizrr, *Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF*, 2026. [Card, 19 December](https://huggingface.co/Akahsizrr/Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF/tree/ceddba8cf73e74c76dae1dfb22422260ef6536ac)

- **Showed:** a quarter off everything beside the diagonal of the columns' square, and 5 % of the mean diagonal on top, "to prevent overfitting to low-variance calibration directions". On eight layers and texts not learnt from this beat both the full square and the diagonal alone; no figures. It had learnt from 131,072 words.
- **Here:** at 30B with 26 places for each column 16 % less KL, in every kind of text; damping 0.1 alone 6 %. In a 35B model of experts 10 % (T54). With it the 30B quant went from 17 to 32 % ahead of the maker's (T55). At 0.6B with 12 places each took 5 to 6 % off; on a small model of experts with enough text it cost 5 % (T51). We damp by 0.1, and `gauge` decides on the quarter (T53).
- **In:** `make --shrink 0.25 --damp 0.05`; among the ways that `gauge` tries.
- **Open it** before you fit a wide model to few texts. Our own sweep for this very model had read this card, noted two other figures and passed over this one.

## Bits where they pay: RCO
Michael Helcig and Dan Alistarh, *Model Compression with Exact Budget Constraints via Riemannian Manifolds*, 2026. [arXiv 2605.00649v3](https://arxiv.org/abs/2605.00649v3)

- **Showed:** bits a layer found by the gradient of the real loss. Qwen3-8B at 2.5 bits: perplexity on C4 24.7, against 31.2 when prices are simply added up. At 4 bits 17.5 against 17.7: adding up is good enough there.
- **Here:** we add up. 3 % more bytes where the prices say cut KL by 26 % (T27). Kinds of matrices add up within 7 % (T15).
- **In:** `make.py --budget`, `allocate.py`; not their method.
- **Open it** below 3.5 bits.

## Retraining: NVIDIA's distillation
Meng Xin and 28 others, *Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery*, 2026. [arXiv 2601.20088v3](https://arxiv.org/abs/2601.20088v3)

- **Showed:** trained to match the original's answers, Llama Nemotron Super V1 came to KL 0.004 with 0.3 billion words, judged on held-out text of the training set. Trained on the right next words instead: 0.311, though its loss equals the original's.
- **Here:** not done. A maker's retrained quant was 23 % closer than plain on public text and 48 % on the model's own answers (T14); rounding by both sides came 17 % closer still, then 32 % (T32, T55).
- **Open it** when rounding is not close enough and you can pay for the training. A small dose brings little: in YAQA's tables tuning after rounding took Llama-3.1-8B-Instruct at 4 bits from 0.013 to 0.012.

## Other values: SHq
Michael Helcig and two others, *SHq: Learnable Grids for LLM Weight Quantization*, 2026. [arXiv 2611.02966v1](https://arxiv.org/abs/2611.02966v1)

- **Showed:** sixteen fitted values and a scale with a sign: 41 to 67 % less KL than NVFP4 at the same 4.5 bits. Their NVFP4 had no scale search.
- **Here:** against searched NVFP4 16 % (T10). Without the sign a tie.
- **In:** no script. It needs a kernel of its own.
- **Open it** if you write the kernel anyway.

## Which experts get more
- **Not by use alone.** Jiaqi Chen and four others, *ProQuant*, 2026, [arXiv 2610.30779v1](https://arxiv.org/abs/2610.30779v1). Qwen3-30B-A3B-Instruct-2507 at 2 bits an expert: mean score 47.8 with use counted in, 61.4 without.
- **Not by one field's texts.** Wanqi Yang and six others, *AlphaQ*, 2026, [arXiv 2606.04980v1](https://arxiv.org/abs/2606.04980v1). OLMoE-1B-7B at 3 bits: experts priced on one kind of text scored 26.0 to 27.0, equal bits 27.4.
- **Shared experts and attention need more.** Pingzhi Li and four others, *QuantMoE-Bench*, 2024, [arXiv 2406.08155v2](https://arxiv.org/abs/2406.08155v2). Mean score 65.35 against 64.30 for GPTQ with equal bits.
- **Here:** the most used experts kept in NVFP4 still left KL 0.079 against all in NVFP4 (T3). Use times error came next (T6).
- **In:** `calibrate.py`, `allocate.py`, `prices.py`. **Open them** below 4 bits an expert.

## Rare experts: FEED
Houji Wen and eight others, *No Expert Left Behind: Calibrating MoE Quantization from the Router Itself*, 2026. [arXiv 2612.29854v1](https://arxiv.org/abs/2612.29854v1)

- **Showed:** inputs made up from the router's weights. At 3 bits Qwen3-30B-A3B's mean score rose from 47.9 to 54.0. At 4 bits by 0.4, and Qwen2-57B-A14B's fell by 0.5.
- **Here:** we took another way, the layer's average. It helps where the layer is well known and hurts where it is not (T22, [figures](prices.md#rare-experts)). Theirs is not tried.
- **In:** `make.py --borrow`.
- **Open it** for 3 bits. [EAQuant](https://arxiv.org/abs/2506.13329v3) (Zhongqian Fu and six others, 2025) picks more real texts instead.

## Texts to learn from
What others learn from when they pass errors on, and what we did:

| Who, for what | Words | Against learning by heart |
|---|---|---|
| YAQA | 20 million by the sketch we use. By its other one, Qwen3-8B at 2 bits, 4 million gave KL 0.227, 16 million 0.212 and 130 million 0.205 | Next to no damping: 0.0001 |
| H-Scale, NVFP4 | 34 million | |
| [GSQ](https://arxiv.org/abs/2604.18556v3) (Alireza Dadgarnia and six others, 2026), 2 bits | 17 million | Three collections, not one: Qwen3.6-35B-A3B scored 2.6 points higher |
| G²PTQ | 2 million; experts 17 million | |
| [sandpies](https://huggingface.co/sandpies/Muse-Glimmer-1.5-30B-OpenUncensored-Calib-NVFP4-Basalt), [L3Digital](https://huggingface.co/L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt), Muse Glimmer 30B, NVFP4 | 1.05 million, 53 for each column of the widest matrix | Four collections, damping 0.01 |
| KLDQ v4, the same model | 0.13 million, 7 for each column | Shrinking |
| **We, the same model,** first quant | 0.23 million, 12 for each column | Nothing: it knew them by heart (T50) |
| **We,** the last quant | 1.15 million, 57 for each column | Shrinking by 13 %, damping 0.022 (T55) |

**A method comes with its amount of text.** We took YAQA's rule and a hundredth of its words. Trust the few less (T51): that did three times as much as twice the words (T56).

- Miles Williams and Nikolaos Aletras, *On the Impact of Calibration Data in Post-training Quantization and Pruning*, 2023, [arXiv 2311.09755v2](https://arxiv.org/abs/2311.09755v2). Fifty sets of texts moved GPTQ's mean score on OPT-6.7B by up to 1.6 points.
- Shigeng Wang and four others, *Attend to Your Own Thoughts*, 2026, [arXiv 2608.01078v1](https://arxiv.org/abs/2608.01078v1). Three-valued weights: a reasoning model collapses on mathematics and code unless it learns from its own reasoning.
- **Here:** four times the public text made the model's own answers 6 % worse (T24).
- **In:** `texts.py answers`. **Open them** before you gather a large set.

## The judge
- Miloš Nikolić and three others, *Displacement Is Not Direction*, 2026, [arXiv 2606.19558v1](https://arxiv.org/abs/2606.19558v1). Over 28 quants of Qwen3.6-35B-A3B KL follows the test scores (rank correlation -0.72). Among those under 0.064 not at all (0.00). **Below that, test real answers.**
- Beatriz Almeida Felicio, *How Divergence Becomes Decision Flips in Compressed Language Models*, 2026, [arXiv 2610.00694v1](https://arxiv.org/abs/2610.00694v1). 802 altered copies of 19 models: compared across models, KL names the wrong one in 11 % of pairs, total variation in 1 %. **Compare KL only for one model on the same texts.**
- **Here:** two quants level in KL were 0.0073 apart in loss on the real next word (T13). We give KL, same first word and loss.
- **In:** `judge.py`, `quality.py`. **Open them** before you promise anything from a KL.

## Norms
- Liang Li and three others, *Norm Tweaking*, 2023, [arXiv 2309.02784v2](https://arxiv.org/abs/2309.02784v2). After rounding only the norms are tuned, once. BLOOM-7B on LAMBADA: 57.5 % after one round, 52.1 after five, 11.3 after fifty.
- [GPTQModel, request 3255](https://github.com/ModelCloud/GPTQModel/pull/3255), 2026. Against the original's answers, 75 seconds on an H100: perplexity on C4 7.6 % lower for Qwen3-0.6B in 4-bit GPTQ, 0.7 % for TinyLlama.
- **Here:** after both sides 0.6 % at 30B (T44). **In:** no script. **Open the request** if you round by one side or with plain scales: there it may still pay.

## NVFP4 itself
- Vage Egiazarian and ten others, *Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization*, 2025, [arXiv 2509.23202v3](https://arxiv.org/abs/2509.23202v3). Weights only, Llama-3.1-8B-Instruct, share of the original's score: plain 98.0 %, GPTQ on plain scales 98.0, turned by a Hadamard matrix 96.8. **Do not rotate.** In KL we do see GPTQ's gain (T10). MXFP4 lost more there (95.6 %) and here (T26).
- Sergii Kozyrev and Davyd Maiboroda, *Why Gated DeltaNet Survives 4-Bit Quantization*, 2026, [arXiv 2609.04098v1](https://arxiv.org/abs/2609.04098v1). Every linear layer of Qwen3.8-27B in NVFP4, recurrent ones and activations too: 0.5 points lost over five tests. Matrices that an engine joins need one common scale. **In:** `make.py` gives them one. **Here:** in Qwen4-35B-A3B the projections of attention and recurrent layers in NVFP4 cost more KL than all its experts (T43).

## Drafters
We have no trial of our own.

- [vLLM Speculators, verifier precision](https://docs.vllm.ai/projects/speculators/en/latest/research/hyperparameter-tuning/verifier-precisions/dflash2-qwen3-8b-quantized-verifier-distillation-shangrilar/), 2026. Qwen3-8B in NVFP4: 2.956 words a round when the drafter's last steps were trained on the quant, 2.958 on the original. **Training on the quant gained nothing.**
- Jaeyeon Kim and two others, *Quantize the Target, Quantize the Drafter*, 2026, [arXiv 2607.04244v2](https://arxiv.org/abs/2607.04244v2). Qwen3.5-4B: a drafter in 4 bits gives 4.98 words by GPTQ, 4.91 by plain rounding, 5.03 in full.
- **Open them** before you train or shrink a drafter. Count accepted words on your own work.

## Next to try: G²PTQ
Ruikang Liu and ten others, *G²PTQ: Improving LLM Post-Training Quantization with Generalized Gradient Compensation*, 2026. [arXiv 2609.31009v1](https://arxiv.org/abs/2609.31009v1)

Gradients taken afresh before each block. Weights only at 4 bits, against GPTQ: 0.050 to 0.038 on Llama-3-8B, 0.036 to 0.021 on Qwen3-30B-A3B. An 8B model took 1.5 to 2.2 hours and 15 GB. Nobody has shown it on NVFP4.

## Looked at and left out

| Work | Why |
|---|---|
| [Four Over Six](https://arxiv.org/abs/2512.02010v5), Jack Cook and others, 2025 | Two scales to choose from. The search covers both. |
| [SOAR](https://arxiv.org/abs/2605.12245v1), Chengzhu Bao and others, 2026 | Weights only it gained 0.1 to 0.8 points over plain on five models. |
| [OCGQuant](https://arxiv.org/abs/2609.00066v1), Yishan Yao and others, 2026 | Reorders columns for loud activations. Ours stay in full. |
| [FOCUS](https://arxiv.org/abs/2608.01847v1), Xianglong Yan and others, 2026 | Trains the scales; measured with 4-bit activations. |
| [QTIP](https://arxiv.org/abs/2406.11235v4), Albert Tseng and others, 2024 | Closer at the same bits, but both sides must be rotated and it needs its own reader. |
| [Entropy coding](https://arxiv.org/abs/2606.15789v1), Hongshi Tan and others, 2026 | The codes of one 30B NVFP4 quant hold 3.90 of 4 bits (MEASURED). Nothing to win. |
