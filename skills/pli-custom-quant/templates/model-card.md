---
license: THE ORIGINAL'S
base_model: ORG/MODEL
base_model_relation: quantized
pipeline_tag: text-generation
tags: [nvfp4]
---
<!-- Fill in, delete what does not apply, then go through "Before it goes out" below and delete that too. -->

# NAME

[ORG/MODEL](https://huggingface.co/ORG/MODEL) with its matrices in FORM, made from the original weights: SIZE GB for SIZE GB. By one judge on the same texts its answers are N % closer to the original's than those of [the best quant there was](https://huggingface.co/ORG/QUANT).

| By the same judge | GB | KL to the original | Same first word | Loss on the real next word (original N) | KL on the model's own answers |
|---|---:|---|---:|---:|---|
| **This quant** | | | | | |
| [The best other](https://huggingface.co/ORG/QUANT) | | | | | |
| The usual rounding | | | | | |

MEASURED on DATE, CARD, one run each: N texts, N places, from SOURCES the rounding never saw. KL in nats a place, 0 is the original itself. In brackets 95 % when whole texts are drawn anew.

## Run it

```sh
THE COMMAND AS IT WAS TRIED
```

ENGINE and VERSION on CARD. Other engines and cards: not tried.

| Card, power, chats | First word after N words | Words a second | Card memory | The best other, same day |
|---|---:|---:|---:|---:|
| | | | | |

## How it was made

Scales searched, errors passed on over both sides of each matrix, learnt from N public texts (SOURCES, LICENCES) and N of the model's own answers. Untouched: head, table of words, norms, WHAT ELSE. Activations are not rounded. Made with [PLI Custom Quant](https://github.com/ProprietaryLegal/pli-custom-quant).

## What is worse, and what was not tried

THE KIND OF TEXT THAT LOST MOST. TESTS NOT RUN.

## Licence and thanks

THE ORIGINAL'S TERMS FOR A CHANGED MODEL, ITS NOTICE, WHOSE WORK WENT IN.

<!--
Before it goes out
- Every figure comes from a file of the run and says MEASURED, UPSTREAM or ESTIMATE. A failed check is told as well.
- For a pack of our own reader say also: base and overlay, reader and version, rank layout, which loaders refuse it, checksums.
- Only the files on your list: no log, no text, no name of a person, machine or folder, in files, names or history.
- Download it into an empty folder and start it from this card alone. Open every link.
- The word to publish has been given.
-->
