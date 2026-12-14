# AllenAI vla-evaluation-harness passes

The `*-allenai-*` files in `results/` were scored on AllenAI's vla-evaluation-harness, the harness behind the
LIBERO-Plus leaderboard. Their `protocol_id` is `vla-eval@6cc3e1bd9fc4bed26fb0a3aabd342c5fed11ca09`: the harness at that
commit, with the settings below. The leaderboard itself pins no harness commit; we record the one we ran.

| setting | value |
|---|---|
| harness commit | `6cc3e1bd9fc4bed26fb0a3aabd342c5fed11ca09` |
| benchmark config, LIBERO-Plus | `configs/benchmarks/libero_plus/all.yaml`, as shipped |
| benchmark config, LIBERO-Plus-Plus | the same configuration, with the task list replaced by the 10,000 frozen cases (each case's own scene file and initial-state row) |
| environment seed | 7 for every pass; 8 for the second pass on LIBERO-Plus (the `seed` of each file) |
| trials per case | 1 |
| start state | LIBERO-Plus: row 0 of the case's initial-state file. LIBERO-Plus-Plus: the row the case names |
| settle steps, step limits | 10; 220, 280, 300 and 520 policy steps for `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`, as shipped |
| policy server | the harness's own pi0.5 server code (`pi0.py`, unmodified), wrapped so that it reads the rewrite table and logs each call |
| model config | openpi `pi05_libero` |
| image size sent to the model | 224 px (`image_resolution: 224`, the value of the harness's shipped pi0 LIBERO server config) |
| actions executed per policy query (`replan_steps`) | 5 (`chunk_size: 5`). The harness's `pi05_libero` config executes 10 |
| flow-matching steps (`num_steps`) | 5 (`num_inference_steps: 5`). The harness leaves openpi's default of 10 |
| flow-matching noise | not seeded by the harness |
| instruction | each case's instruction replaced by its entry of a fixed rewrite table, looked up per case; no language-model call during the pass |

The two policy settings that differ from the harness defaults (5 actions per query, 5 flow-matching steps) are the
settings the same weights run at on our harness (`protocols/README.md`), so both harnesses score one policy.

## Declared differences from the stock harness

- The gripper snap to -1 or +1 is removed (a wrapper of the benchmark class in place of `LIBEROPlusBenchmark`). It is
  inert in this simulator: robosuite 1.4.0's Panda gripper uses only the sign of the gripper action.
- The orientation state is sent without the antipodal flip of the quaternion, as the weights were trained on
  robosuite's convention.
- The wrist image and the state are sent explicitly.
- The harness's stall watchdog is raised from 1,200 s to 7,200 s, so that long Sensor Noise episodes of `libero_10`
  are not killed, and the server timeout is 120 s.
- The simulator image is built from the same assets revision as our harness (`dd2bd61b`).

## Files

| file | set | rewriter | environment seed | seven-axis mean (%) |
|---|---|---|---|---|
| `pi05-foursquare-gpt-allenai-s7-lp` | LIBERO-Plus | GPT-6 Astra | 7 | 93.29 |
| `pi05-foursquare-gpt-allenai-s8-lp` | LIBERO-Plus | GPT-6 Astra | 8 | 93.07 |
| `pi05-foursquare-gpt-allenai-s7-lpp` | LIBERO-Plus-Plus | GPT-6 Astra | 7 | 93.27 |
| `pi05-foursquare-qwen38-allenai-s7-lp` | LIBERO-Plus | Qwen3.8-2.4T-A95B | 7 | 93.17 |
| `pi05-foursquare-qwen38-allenai-s8-lp` | LIBERO-Plus | Qwen3.8-2.4T-A95B | 8 | 93.21 |
| `pi05-foursquare-qwen38-allenai-s7-lpp` | LIBERO-Plus-Plus | Qwen3.8-2.4T-A95B | 7 | 93.47 |

The seven-axis means are recomputed from the files by `results/recompute.py`; they are the AllenAI columns of Tables
IV and VII of the paper. The leaderboard number is the seven-axis mean on LIBERO-Plus.
