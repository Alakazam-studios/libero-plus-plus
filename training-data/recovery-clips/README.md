# Robot-start recovery clips

This folder generates the 6,480 robot-start recovery clips of stage 1 (paper, Methods, first stage, and Table
"Training data by source and stage"). Each clip is the first 25 frames of a successful rollout. The rollout starts
from a displaced arm. A scripted servo moves the gripper back to its start pose, and then a π0.5 policy does the task.
Stage 1 appends each clip 4 times: 6,480 x 25 x 4 = 648,000 frames, 22.5 % of the stage-1 frames.

We do not redistribute the recorded clips. The code here is adapted from the LIBERO-Plus RL recovery pipeline. The code
is unchanged; only module headers, one import path and a few docstring words were edited.

## Files

| file | what it does |
|---|---|
| `make_gen_spec.py` | For one generation seed, writes a fixed robot-start offset for each (task, trial) of the 40 tasks x 50 trials. |
| `robot_rest/selector.py` | `unit_direction`: a 7-D standard-normal vector, normalised to length 1. It also reads the spec and gives each episode its offset. |
| `robot_rest/runtime.py` | `RobotRestEnv`: after every reset, puts the arm at nominal + offset and rebuilds the OSC controller state there. LIBERO's `set_init_state` then restores the recorded start, as the LIBERO-Plus benchmark does. |
| `robot_rest/recovery.py` | `RecoveryTeacher`: the scripted servo that steers the gripper back to its start pose. |
| `recorder.py` | `RecordingEnv`: writes each successful episode as one npz file. |
| `clip_plan.py` | Joins each recording to its recovery log, flattens the recordings into one folder, and prints the clip plan. |
| `build_rft_dataset.py` | Appends the clips to a copy of the LIBERO-Plus LeRobot v2.1 dataset (`--clips DIR 25 4`). |

## The recipe, with the numbers of the paper's clips

1. **Start offsets** (`make_gen_spec.py SEED OUT`). Trial t of task i gets the offset
   `unit_direction(default_rng([SEED, i, t])) * m`. The magnitude m cycles over t with
   `(0.1, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.4, 0.5)` rad, so the shares of the trials are:
   0.1 rad 10 %, 0.2 rad 10 %, 0.3 rad 20 %, 0.4 rad 30 %, 0.5 rad 30 %. The magnitude is the Euclidean length of
   the 7-joint offset. It is not a per-joint offset, and it is not drawn uniformly in [0.1, 0.5]. The paper's clips used
   seeds 5101, 5102, 5103 and 5104. Seeds 42, 777 and 20260922 are refused: they are the benchmark's seed, the
   held-out seed and the reinforcement-learning seed.
2. **Rollouts.** RLinf's LIBERO evaluation runs on the 40 tasks of the four LIBERO suites, 50 trials per task, from
   LIBERO's recorded start states, with at most 480 steps per episode. Each episode:
   - The env is built with `RobotRestEnv(env, offset, teacher=RecoveryTeacher(settle_steps=10, max_steps=60))`.
     The teacher's other defaults are `pos_tol=0.01` m, `ori_tol=0.05` rad and `gain=1.0`.
   - After the 10 settle steps of the benchmark's dummy action, the teacher steers the gripper back to the pose it had
     when the start state was restored. This "recovery position" is a delta-EEF action in the policy's own action
     space, with the gripper open. It stops within tolerance or after 60 steps. The steer-back took a median of 10
     steps at 0.5 rad and at most 15.
   - The policy then does the task. The policy is π0.5 trained on the LIBERO-Plus training data and one DAgger round;
     its weights are not released here.
   - `RecordingEnv` (outermost wrapper, `LIBERO_RECORD_DIR=<dir>`, `LIBERO_RECORD_SKIP=10`) records each frame before
     its action, with the EXECUTED action (the teacher's while it steers). The settle steps are not recorded. It
     writes only successes, which removes, for example, rollouts where the recovery motion disturbed the objects.
   - The teacher's log (`log_dir`) gets one line per recovery: its steps and the episode's offset.
3. **Successes.** 1,910 + 1,904 + 1,901 + 765 = 6,480 episodes for seeds 5101 to 5104. Seed 5104 recorded fewer of its
   2,000 starts.
4. **Clip plan** (`clip_plan.py RECORDINGS LOGS FLAT 25 4 <base>/meta/info.json`). Episodes with no recovery log are
   dropped; there were 0 of 6,480. The plan printed: 6,480 episodes x 4 copies x 25 frames = 648,000 frames, 0.225 of
   the mix. Of these, 212,464 frames (32.8 % of the clip frames, 7.4 % of all stage-1 frames) show the scripted
   steer-back; the other 67.2 % of the clip frames show the policy starting the task. 25 frames = the longest
   steer-back (15) + one action chunk (10), so every steer-back frame trains on a real, unpadded chunk.
5. **Merge into LeRobot v2.1**
   (`RFT_WORKERS=96 python build_rft_dataset.py <LIBERO-Plus LeRobot> <out> <empty dir> --clips FLAT 25 4`).
   - The original 14,347 episodes (2,238,036 frames) are symlinked unchanged.
   - Each clip is appended 4 times as a 25-frame episode, with the base parquet schema and LeRobot's AV1 settings
     (libsvtav1, g=2, crf=30, yuv420p, 20 fps). Gripper actions are snapped to -1/+1. Per-episode stats are written in
     LeRobot's form.
   - The task index comes from the scene file's name (`language_of`), and it must be one of the 40 tasks.
   - The receipt (`meta/rft_receipt.json`) of the stage-1 build reads 25,920 appended episodes, 648,000 appended
     frames, 40,267 episodes and 2,886,036 frames in total.

## Stage 1

- Training starts from the official π0.5 base weights.
- All weights train for 10,000 steps (RLinf `train_vla_sft.py`, per-GPU micro-batch 16).
- The data is the merged dataset of step 5. The frames drawn are 77.5 % LIBERO-Plus training data and 22.5 % recovery
  clips.
- One demonstration per task and 160 recovery clips are held out for the validation loss.

## Environment and integration

- `LIBERO_RECORD_DIR`, `LIBERO_RECORD_SKIP` and `LIBERO_RECORD_MAX_STEPS` (recorder).
- `LIBERO_ROBOT_REST_RECOVER`: the teacher's settings as JSON, for example
  `{"settle_steps": 10, "max_steps": 60, "log_dir": "<dir>"}`.
- `LIBERO_ROBOT_REST_HELDOUT`: the spec of step 1 (`robot_rest/selector.py`).
- `RFT_WORKERS`: encoder processes for the merge (default 32).

The patches that wire these wrappers into RLinf's LIBERO env factory are not released. They do three things: they put
the spec's offset for (task, trial) into the env parameters, they wrap the env with `wrap_robot_rest` and then
`wrap_recording`, and they rebuild the env for every evaluation episode, because each (task, trial) has its own offset.
`make_gen_spec.py` also needs the 40-task suite registered in RLinf as `libero_joint40`: the union of the tasks of
`libero_spatial`, `libero_object`, `libero_goal` and `libero_10`. A task's index in that suite is the `i` of step 1,
so the suite order changes the offsets.
