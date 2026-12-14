# Evaluation protocols

Every per-case file in `results/` names the protocol it was scored under (`protocol_id` in `results/MANIFEST.json`).
Scores compare only inside one protocol: a change of policy settings is a new protocol, even on the same cases.

Five protocols ran on our harness, and one on the AllenAI leaderboard harness:

| protocol_id (sha256, first 8 hex) | policy family | case set | result files |
|---|---|---|---|
| `ee3f0803` | pi0.5 (openpi) | LIBERO-Plus, 10,030 cases | `pi05-*-lp` (our harness), `vladrop-lp` |
| `e3356e4c` | pi0.5 (openpi) | LIBERO-Plus-Plus, 10,000 cases | `pi05-*-lpp` (our harness), `vladrop-lpp` |
| `089c08c6` | OpenVLA-OFT | LIBERO-Plus | `openvla-oft-*-lp` |
| `47babd88` | OpenVLA-OFT | LIBERO-Plus-Plus | `openvla-oft-*-lpp` |
| `de6b4b0d` | FLUX-3 Action | LIBERO-Plus | `flux3-*-lp` |
| `vla-eval@6cc3e1bd` | pi0.5 on the AllenAI harness | both sets | `*-allenai-*` ([allenai-vla-eval.md](allenai-vla-eval.md)) |

The full ids are in `results/MANIFEST.json`. VLADrop runs the pi0.5 protocols with one declared change, the
normalisation statistics that ship with its checkpoint ([vladrop-norm-stats.md](vladrop-norm-stats.md)).

## What a protocol id is

A protocol is one JSON object that holds every setting of an evaluation. Its id is the sha256 of that object as
canonical JSON, `json.dumps(obj, sort_keys=True, separators=(",", ":"))`. Every per-case record of a pass stores the
id, so a score cannot be computed across two protocols by accident. The objects also hold documentation strings and
paths of our internal infrastructure, which this release does not reproduce. The fields that define an episode are
listed below, copied from the five objects. Each object was checked to hash to its id.

## The episode, common to the five protocols

| field | value |
|---|---|
| trials per case | 1 |
| suites | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` |
| start state | LIBERO-Plus: row 0 of the case's initial-state file. LIBERO-Plus-Plus: the row the case names in the frozen case list |
| settle | 10 steps of the action `[0, 0, 0, 0, 0, 0, -1]` (gripper open) before the policy acts; these steps are not counted in `steps` |
| step limit (policy steps) | `libero_spatial` 220, `libero_object` 280, `libero_goal` 300, `libero_10` 520 |
| episode end | the first step at which the task's success predicate holds (`done` from `env.step`, LIBERO's `_check_success`), else the step limit |
| instruction | the case's instruction as shipped by the benchmark, never cleaned. A policy's own preprocessing of it (a rewrite table, a language stage) is a property of the checkpoint and is recorded per pass |
| camera frames | rendered at 256 x 256 px and rotated 180 degrees |
| state | end-effector position, robosuite `quat2axisangle` of its orientation, gripper joint positions (8 values) |
| environment seed | 42 |
| per-case seed | `int(sha256(VERSION + "#" + suite + "/" + name + "#pass" + str(k)).hexdigest()[:10], 16)`, where `k` is the pass index (the `seed` of our-harness files) and `VERSION` a fixed string of the protocol object. The seed of a policy call is `case_seed * 1000 + s`, `s` the policy steps after the settle steps |
| simulator | MuJoCo 3.2.3, robosuite 1.4.1, LIBERO-Plus at commit `4976dc30028e805ff8094b55501d532c48fec182`, assets revision `dd2bd61b7d9a6fef1abc52d606e983b41886a149` (sha256 `96764a4b`) |
| glass blur (Sensor Noise levels 41 to 50) | LIBERO-Plus's own `env_wrapper.glass_blur` |
| batching, compilation | off, none |
| errors | an infrastructure failure re-runs the case. An exception inside a running episode (simulator step, rendering, a non-finite action) scores the case as a failure |

The LIBERO-Plus protocols pin the authors' case manifest (sha256 `faa87cce`, 10,030 cases). The LIBERO-Plus-Plus
protocols pin our frozen case list instead (roster sha256 `ea82d122`, manifest sha256 `e8ced40b`, 10,000 cases); the
case set and start states are the only fields in which `e3356e4c` differs from `ee3f0803`, and `47babd88` from
`089c08c6`.

## The policy side, per family

| field | pi0.5 (`ee3f0803`, `e3356e4c`) | OpenVLA-OFT (`089c08c6`, `47babd88`) | FLUX-3 Action (`de6b4b0d`) |
|---|---|---|---|
| image sent to the policy | 224 x 224 px (`openpi_client` `resize_with_pad`, uint8) | the 256 px frames; the server applies the authors' chain (JPEG round trip, Lanczos to 224 px, 0.9 centre crop) through openvla-oft's `prepare_observation` | the 256 px frames, the size FLUX-3 Action trains on |
| actions executed per policy query | 5 | 8 | 5 |
| action chunk the policy returns | 10 x 32 | 8 x 7 | 20 x 7 |
| flow-matching steps | 5 | none (regression head) | 4 |
| noise | standard normal, shape 1 x 10 x 32, float32, CPU `torch.Generator` seeded with the call seed | none | the server's sampler seeded with the call seed |
| normalisation statistics | pinned by the protocol (sha256 `b3a44bb2`) | per checkpoint (OpenVLA-OFT+: the authors' statistics, unnorm key `libero_10`) | per checkpoint |
| software | openpi `215abfb217dbac7d5f1273282331b9b1866c0479`, torch 2.7.1, `openpi_client` 0.1.0 | openvla-oft `e4287e94541f459edc4feabc4e181f537cd569a8`, its transformers fork `bc339d9ad707454c0c115970db43c260067c61ab`, Python 3.10, torch 2.2.0 | flux-action `830f1ce178d7aea52f18fde31d8e8e36ce6bae21`, Python 3.12, torch 2.10.0 |
| instruction | per checkpoint, as above | per checkpoint | as sent, no decode |

FLUX-3 Action is licensed under the FLUX Kommunity License v1.0; see the notice in `results/MANIFEST.json`.
