# Training data generators

This folder holds the code that generated the training data of π0.5-Foursquare (paper, Methods, and Table "Training
data by source and stage"). We release the generators only. No rendered frame, no recorded clip and no dataset file
is redistributed. The reasons:

- The data is derived from the LIBERO demonstrations, the LIBERO-Plus simulator assets and a π0.5 policy. Each of these
  has its own source and terms.
- The data is large: 648,000 clip frames and 270,685 rendered frames, stored as video.

The camera draws, the splits and the start offsets are seeded, and the seeds are in the code. The policy rollouts are
not bit-reproducible, so a rerun of `recovery-clips/` gives a similar set of successes, not the same one. Each
generator runs on your own checkouts of LIBERO, LIBERO-Plus and RLinf.

| folder | generates | used in |
|---|---|---|
| `recovery-clips/` | 6,480 robot-start recovery clips: displaced arm start (7-joint offset of length 0.1 to 0.5 rad), scripted steer-back to the start pose, the task done by a π0.5 policy, successes only, first 25 frames kept, appended 4 times to the LIBERO-Plus LeRobot v2.1 dataset | stage 1 and stage 2 |
| `camera-render/` | 270,685 re-rendered frames of the 1,600 LIBERO training demonstrations, each from a newly drawn camera pose, and the exclusion list that drops the 125,079 frames within 10 deg of a same-task test camera (145,606 kept) | stage 2 |
| `encoder-stage/` | the stage-2 data mix and training hooks (vision-encoder LoRA, rank 16), with the paper run's sampling weights | stage 2 |

## The two training stages

1. **Stage 1, full fine-tune.**
   - Starts from the official π0.5 base weights and trains all weights for 10,000 steps.
   - Data: the LIBERO-Plus training data (14,347 demonstrations, 2,238,036 frames, 77.5 % of drawn frames) and the
     recovery clips (6,480 x 25 frames x 4 copies = 648,000 frames, 22.5 %).
2. **Stage 2, vision-encoder LoRA.**
   - Starts from the stage-1 checkpoint, freezes every base weight, and trains a rank-16 LoRA on the SigLIP encoder's
     MLPs for 2,000 steps.
   - Learning rate: 5e-4 peak, 500 warm-up steps, cosine decay to 5e-6. Batch: 128.
   - Data: LIBERO-Plus 44.5 %, recovery clips 22.5 %, re-rendered views 33.0 %.

## Run order

1. `recovery-clips/`: write the generation specs, run the rollouts with the recovery teacher and the recorder, write
   the clip plan, and merge the clips into the LIBERO-Plus LeRobot dataset. That gives the stage-1 data.
2. `camera-render/`: build the job set, compute the kept frames, render, convert the bank to LeRobot (not released;
   see that README), and compute the exclusion list.
3. `encoder-stage/`: build the stage-2 mix with `build_mix.py` from the stage-1 data, the bank and the exclusion
   list, then train with the hooks.

Each folder's README gives its commands and its numbers.

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `LIBERO_PLUS_FORK` | `camera-render` | Your checkout of https://github.com/sylvestf/LIBERO-plus at commit `4976dc30028e805ff8094b55501d532c48fec182` (default `./LIBERO-plus`). |
| `MUJOCO_GL=osmesa` | `camera-render/pairs/driver.py` | Off-screen rendering on CPU. |
| `LIBERO_RECORD_DIR`, `LIBERO_RECORD_SKIP`, `LIBERO_RECORD_MAX_STEPS` | `recovery-clips/recorder.py` | Where successful rollouts are written, and the settle steps not recorded (10). |
| `LIBERO_ROBOT_REST_RECOVER` | `recovery-clips/robot_rest` | The recovery teacher's settings as JSON. |
| `LIBERO_ROBOT_REST_HELDOUT` | `recovery-clips/robot_rest` | The start-offset spec written by `make_gen_spec.py`. |
| `RFT_WORKERS` | `recovery-clips/build_rft_dataset.py` | Encoder processes for the merge (default 32). |
| `STAGE2_INPUTS`, `STAGE2_BANK_INPUT`, `STAGE2_BANK_SHARE` | `encoder-stage/hooks/build_mix.py` | The bank and exclusion inputs, and the bank's drawn share (0.33). |
| `STAGE2_ARM`, `STAGE2_LAYOUT`, `STAGE2_FRAME_TAGS` | `encoder-stage/hooks` | The arm (`fla`), the starting checkpoint's layout manifest, and the mix's frame tags. |

## Not released

- The RLinf patches that wire the robot-start wrappers into its LIBERO env.
- The trainer wrapper and the stage-1 trainer configuration.
- The step that writes the rendered bank as a LeRobot dataset, and the bank's parity check.

The folder READMEs give the interfaces these steps must provide.

## Tests

```
cd camera-render
PYTHONPATH=. LIBERO_PLUS_FORK=/path/to/LIBERO-plus python3 -m pytest cameras/test_cameras.py pairs/test_exclusion.py
```
