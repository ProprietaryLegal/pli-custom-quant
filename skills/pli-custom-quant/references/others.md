# What have others made of this model?

Ask before any work. Someone may have done it, and what they learnt is free.

```sh
python3 scripts/requant.py others list ORG/MODEL --form nvfp4
python3 scripts/requant.py others same ORG/MODEL ORG/QUANT
```

`list` finds the quants that name the model as their base, and those that only bear its name: look what those were made from. `same` reads a few megabytes of both and answers two questions:

- **Retrained?** The small weights nobody rounds, mostly norms, are held against the original's, byte by byte.
- **By which rule?** Of four NVFP4 matrices, how many codes and scales are those of plain rounding. From 95 % up it is the makers' plain rule, and your own `plain` stands for it. Less: scales searched or errors passed on. **That one is the bar;** its card may say how.

| Ask | Why it decides |
|---|---|
| Which forms exist, and which reader opens each? | A form that loads today beats one that needs a kernel. |
| Was it **retrained**? One changed norm is enough. | A retrained quant is a model of its own. **Never put its matrices beside the original's norms, or the original's beside its.** Round the original, or keep theirs whole. At 30B our rounding of the original came 32 % closer than the maker's retrained quant ([T55](trials.md)). |
| Is one of them **new**? The date stands in the list. | The bar moves. |
| How did the maker train? With four-bit weights in mind? | Then plain rounding may already be close, and the maker's own quant is the bar. |
| **What did they learn from, and what do they do against learning it by heart?** Words, collections, damping, shrinking. | Put the most careful answer into your first list, not the third. Ours at 30B knew its texts by heart, and the remedy lay unread in our own sweep ([T51](trials.md)). |
| Which matrices did they leave alone? | Several makers sparing the same kind is a hint. Your own [prices](prices.md) decide. |
| Whose licence, down the whole chain? | Original, quant, drafter, code, texts. No licence named means no permission. |
| Are activations rounded too? | Many published figures include that loss. Yours may not. |
| How close is it **on the model's own answers**? | A retrained quant shows there what it gained ([F6](findings.md#findings)). |

**One judge for all.** KL figures from two tests cannot be compared: texts, precision and activations differ. Fetch the quant and put it on [the list](prices.md#the-list), or run your own judge on it:

```sh
python3 scripts/requant.py judge quant --model ORIGINAL --texts test.safetensors --out judge --name theirs --quant THEIR_FOLDER
```

It reads plain weights, NVFP4 and INT8 from Model Optimizer and llm-compressor, DeepSeek's MXFP4 and FP8 with one scale a matrix. It judges weights alone.

MEASURED, 29 December 2026: 690 quants name Qwen3-0.6B, six of them NVFP4; 21 more NVFP4 only bear its name. Of seven looked at, all had the original's norms and six the plain rule. The seventh, a week old, was the bar ([T38](trials.md)). In a maker's own NVFP4 of a 30B model all 209 norms of the text model had changed and none of the 504 small weights of its vision tower: retrained ([T9](trials.md)).

Write into [the plan](../templates/plan.md): what you take, what you take and improve, what you leave and why, each with its source.
