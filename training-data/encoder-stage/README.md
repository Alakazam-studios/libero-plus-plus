# Stage 2: the vision-encoder LoRA on the re-rendered camera views

These are the training hooks and the data-mix record of the second stage of π0.5-Foursquare (paper, Methods, and
Table "Training data by source and stage").

- Stage 2 starts from the stage-1 checkpoint.
- It freezes every base weight.
- It trains a low-rank adapter on the MLPs of the SigLIP vision encoder for 2,000 steps.
- The data is a mix of the LIBERO-Plus training data, the recovery clips and the re-rendered camera views.

## The two stages

| | stage 1 | stage 2 |
|---|---|---|
| start | the official π0.5 base weights | the stage-1 checkpoint |
| trained weights | all | only the LoRA adapter: rank 16, alpha 16, dropout 0, float32, on `fc1` and `fc2` of all 27 SigLIP encoder layers; 4,713,984 parameters |
| steps | 10,000 | 2,000 |
| learning rate | from the stage-1 trainer configuration (not released) | 5e-4 peak, 500 warm-up steps, cosine decay to 5e-6 |
| batch | per-GPU micro-batch 16 | 128 |
| LIBERO-Plus training data | 14,347 demonstrations, 2,238,036 frames: 77.5 % of drawn frames | 44.5 % |
| recovery clips | 6,480 clips x 25 frames x 4 copies = 648,000 frames: 22.5 % | 22.5 % |
| re-rendered camera views | none | 145,606 kept frames of 270,685 rendered: 33.0 % |
| held out for the validation loss | one demonstration per task and 160 recovery clips | the same, plus the bank episodes that re-render a held-out demonstration |

The stage-1 data is built by `recovery-clips/` (`build_rft_dataset.py --clips DIR 25 4`). The stage-2 bank is built
by `camera-render/`, and its exclusion list by `camera-render/pairs/exclusion.py`.

## Files

| file | what it does |
|---|---|
| `hooks/encoder_lora.py` | The freeze set and the LoRA adapter (arm `fla`: every base weight frozen, LoRA on), frozen-weight checks and a checked save. It is applied to an RLinf FSDP trainer at commit `d5ec669`. The `control` and `frozen-encoder` arms are the comparison runs; the paper's model uses `fla`. |
| `hooks/build_mix.py` | The data hook. It appends the rendered-view bank to the stage-1 mix and writes `meta/exclude_frames.i64`, the excluded bank frames, which train with weight 0. `--weights-only --split <validation split>` prints the per-frame sampling weights of the three sources. |
| `hooks/stage2_metrics.py` | The per-sample flow-matching loss, split by frame source (`base` or `bank`), camera family and bin, for the training and validation logs. |
| `stage2-sampling.json` | The sampling weights of the paper's run, the frame counts they come from, and the exclusion's digests. |

## Sampling weights (`stage2-sampling.json`)

The weights are per frame and are computed on the effective training frames, that is, each source less its
validation hold-out:

| source | effective frames | weight per frame | drawn share |
|---|---|---|---|
| LIBERO-Plus training data | 2,182,726 (2,238,036 - 55,310 held out) | 1.0 | 0.4455 |
| recovery clips | 632,000 (648,000 - 160 clips x 25 x 4) | 1.7408 | 0.2245 |
| re-rendered views | 142,579 (270,685 - 125,079 excluded - 3,027 held out) | 11.3408 | 0.3300 |

- The clips keep the drawn share they had in stage 1 (c = clips / (plus + clips)).
- The bank's share is `STAGE2_BANK_SHARE` (default 0.33).
- LIBERO-Plus takes the rest.
- The build refuses a mix whose scripted steer-back frames would be drawn below their stage-1 share (212,464 /
  2,886,036 = 7.36 % of frames).

## Environment variables

| variable | read by | meaning |
|---|---|---|
| `STAGE2_INPUTS` | `build_mix.py` | A folder holding the bank (the LeRobot v2.1 dataset of the rendered views, with `meta/frame_tags.npy` and `meta/parity_receipt.json`) and `exclusion/` (the output of `exclusion.py`). |
| `STAGE2_BANK_INPUT` | `build_mix.py` | The bank's folder name under `STAGE2_INPUTS`, when the folder holds more than one input. |
| `STAGE2_BANK_SHARE` | `build_mix.py` | The bank's drawn share (default 0.33). |
| `STAGE2_ARM` | `encoder_lora.py` | `fla` for the paper's model, or `--arm`. |
| `STAGE2_LAYOUT` | `encoder_lora.py` | The tensor layout manifest of the starting checkpoint (name -> shape, dtype); the hook refuses a loaded model that differs. |
| `STAGE2_FRAME_TAGS` | `stage2_metrics.py` | The built mix's `meta/frame_tags.npy`. |

## Use

- `python build_mix.py <stage-1 LeRobot dataset> <out dir>` builds the stage-2 mix.
- `python encoder_lora.py --arm fla <RLinf checkout>` copies itself into
  `rlinf/hybrid_engines/fsdp/encoder_lora.py` and adds six anchored call sites. The copy is byte-identical.
- `python stage2_metrics.py <RLinf checkout>` copies itself into `rlinf/data/datasets/openpi_rlinf/stage2_metrics.py`
  and adds three anchored call sites.
- The trainer was run with `actor.fsdp_config.use_orig_params=true`.

Not released: the trainer wrapper that staged these inputs, applied the hooks, and set the excluded frames' weight to
0 beside the validation hold-out, and the stage-1 trainer configuration. The hooks show what stage 2 changes in the
trainer.

## Provenance

The hooks are the files the training run used. Only comments, docstrings, messages, environment-variable names
(`STAGE2_*`), source tag values and receipt keys were renamed for this release. The algorithm, the constants and the
seeds are unchanged.
