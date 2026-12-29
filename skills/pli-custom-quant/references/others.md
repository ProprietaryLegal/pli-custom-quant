# What have others made of this model?

Ask before any work. Someone may have done it, and what they learnt is free.

```sh
python3 scripts/requant.py others list ORG/MODEL --form nvfp4
python3 scripts/requant.py others same ORG/MODEL ORG/QUANT
```

`list` finds the quants that name the model as their base. Those that do not are found only by searching the name. `same` holds the small weights nobody rounds, mostly norms, against the original's, byte by byte.

| Ask | Why it decides |
|---|---|
| Which forms exist, and which reader opens each? | A form that loads today beats one that needs a kernel. |
| Was it **retrained**? `same` tells. | A retrained quant is a model of its own. **Never put its matrices beside the original's norms, or the original's beside its.** Round the original, or keep theirs whole. |
| How did the maker train? With four-bit weights in mind? | Then plain rounding may already be close, and the maker's own quant is the bar. |
| Which matrices did they leave alone? | Several makers sparing the same kind is a hint. Your own [prices](prices.md) decide. |
| Whose licence, down the whole chain? | Original, quant, drafter, code, texts. No licence named means no permission. |
| Are activations rounded too? | Many published figures include that loss. Yours may not. |

**One judge for all.** KL figures from two tests cannot be compared: texts, precision and activations differ. Fetch the quant and run your own judge on it:

```sh
python3 scripts/requant.py judge quant --model ORIGINAL --texts test.safetensors --out judge --name theirs --quant THEIR_FOLDER
```

It reads plain weights, NVFP4 from Model Optimizer and llm-compressor, DeepSeek's MXFP4 and FP8 with one scale a matrix. It judges weights alone.

MEASURED, 29 December 2026: Qwen3-0.6B had 690 quants that name it, six of them NVFP4. The one looked at had all 38 sampled norms of the original. A maker's own NVFP4 of a 30B model had 15 of 48 changed: retrained.

Write into [the plan](../templates/plan.md): what you take, what you take and improve, what you leave and why, each with its source.
