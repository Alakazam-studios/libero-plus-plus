# Per-case results

One gzipped JSONL file per evaluation pass that the paper reports. A LIBERO-Plus file has 10,030 rows, one per
LIBERO-Plus test case; a LIBERO-Plus-Plus file has 10,000 rows, one per case of the new set. Rows are sorted by
`case_id` and have exactly these seven fields:

| field | meaning |
|---|---|
| `case_id` | `suite/name` of the case |
| `suite` | `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` |
| `task` | `suite/name` of the LIBERO task the case perturbs; both sets use the same 40 tasks |
| `axis` | the perturbation factor: Camera Viewpoints, Robot Initial States, Language Instructions, Light Conditions, Background Textures, Sensor Noise or Objects Layout |
| `level` | the LIBERO-Plus difficulty level (1 to 5). `null` for the 121 LIBERO-Plus cases the authors left unlabelled and for every LIBERO-Plus-Plus case, as that set has no levels |
| `success` | `true` when the episode reached the task's success predicate within the suite's step limit |
| `steps` | simulator steps of the episode, the 10 settle steps excluded |

File names end in `-lp` (LIBERO-Plus) or `-lpp` (LIBERO-Plus-Plus). `MANIFEST.json` gives, for each file, the set, the
case count, the model as the paper names it, the harness, the protocol id, the seed, the sha256 of the weights, the
seven-axis mean and the total, the sha256 of the rows and of the file, and the tables of the paper it reproduces. The
gzip files are deterministic (no file name, mtime 0), so rebuilding them from the same rows gives the same bytes.

## Files

| file | set | model | harness, seed | 7-axis % | total % | paper tables |
|---|---|---|---|---|---|---|
| `pi05-base-lp` | LIBERO-Plus | Base pi0.5 | ours, 0 | 85.71 | 84.72 | I, IV, Va, X |
| `pi05-base-gpt-lp` | LIBERO-Plus | Base pi0.5 with the GPT-6 Astra rewriter | ours, 0 | 88.23 | 87.54 | none |
| `pi05-lp-data-only-lp` | LIBERO-Plus | pi0.5, LIBERO-Plus training data only | ours, 0 | 87.95 | 87.23 | IV |
| `pi05-foursquare-gpt-pass0-lp` | LIBERO-Plus | pi0.5-Foursquare | ours, 0 | 93.51 | 93.29 | IV, Vb, VII, X |
| `pi05-foursquare-gpt-pass1-lp` | LIBERO-Plus | pi0.5-Foursquare | ours, 1 | 93.33 | 93.10 | IV, Vb, VII, X |
| `pi05-foursquare-gpt-allenai-s7-lp` | LIBERO-Plus | pi0.5-Foursquare | AllenAI, 7 | 93.29 | 93.02 | IV, VII |
| `pi05-foursquare-gpt-allenai-s8-lp` | LIBERO-Plus | pi0.5-Foursquare | AllenAI, 8 | 93.07 | 92.76 | IV, VII |
| `pi05-foursquare-qwen38-lp` | LIBERO-Plus | pi0.5-Foursquare, Qwen rewriter | ours, 0 | 93.37 | 93.18 | IV, VII |
| `pi05-foursquare-qwen38-allenai-s7-lp` | LIBERO-Plus | pi0.5-Foursquare, Qwen rewriter | AllenAI, 7 | 93.17 | 92.86 | IV, VII |
| `pi05-foursquare-qwen38-allenai-s8-lp` | LIBERO-Plus | pi0.5-Foursquare, Qwen rewriter | AllenAI, 8 | 93.21 | 92.89 | IV, VII |
| `pi05-foursquare-qwen35-9b-lp` | LIBERO-Plus | pi0.5-Foursquare, Qwen3.5-9B rewriter | ours, 0 | 92.91 | 92.67 | VII |
| `vladrop-lp` | LIBERO-Plus | VLADrop | ours, 0 | 82.56 | 81.69 | IV, Va |
| `openvla-oft-base-lp` | LIBERO-Plus | OpenVLA-OFT+ | ours, 0 | 81.07 | 79.82 | IV, Va |
| `openvla-oft-data-rewriter-lp` | LIBERO-Plus | OpenVLA-OFT+ + data + rewriter | ours, 0 | 88.31 | 88.22 | IV, Vb |
| `flux3-lp-data-only-lp` | LIBERO-Plus | FLUX-3 | ours, 0 | 81.94 | 81.83 | Vb |
| `flux3-data-lp` | LIBERO-Plus | FLUX-3 + data | ours, 0 | 82.52 | 82.68 | Vb |
| `pi05-base-pass0-lpp` | LIBERO-Plus-Plus | Base pi0.5 | ours, 0 | 85.64 | 84.74 | I, IV, Va, X |
| `pi05-base-pass1-lpp` | LIBERO-Plus-Plus | Base pi0.5 | ours, 1 | 85.88 | 84.95 | I, IV, Va, X |
| `pi05-lp-data-only-lpp` | LIBERO-Plus-Plus | pi0.5, LIBERO-Plus training data only | ours, 0 | 87.43 | 86.72 | IV |
| `pi05-foursquare-gpt-lpp` | LIBERO-Plus-Plus | pi0.5-Foursquare | ours, 0 | 93.59 | 93.37 | IV, Vb, X |
| `pi05-foursquare-gpt-allenai-s7-lpp` | LIBERO-Plus-Plus | pi0.5-Foursquare | AllenAI, 7 | 93.27 | 92.96 | IV |
| `pi05-foursquare-qwen38-lpp` | LIBERO-Plus-Plus | pi0.5-Foursquare, Qwen rewriter | ours, 0 | 93.55 | 93.34 | IV |
| `pi05-foursquare-qwen38-allenai-s7-lpp` | LIBERO-Plus-Plus | pi0.5-Foursquare, Qwen rewriter | AllenAI, 7 | 93.47 | 93.21 | IV |
| `vladrop-lpp` | LIBERO-Plus-Plus | VLADrop | ours, 0 | 82.86 | 81.94 | IV, Va |
| `openvla-oft-base-lpp` | LIBERO-Plus-Plus | OpenVLA-OFT+ | ours, 0 | 82.27 | 81.07 | IV, Va |
| `openvla-oft-data-lpp` | LIBERO-Plus-Plus | OpenVLA-OFT+ + data | ours, 0 | 88.82 | 88.57 | IV, Vb |
| `openvla-oft-data-rewriter-lpp` | LIBERO-Plus-Plus | OpenVLA-OFT+ + data + rewriter | ours, 0 | 89.44 | 89.42 | IV, Vb |

"ours" is our harness under the protocol in `MANIFEST.json` (`../protocols/README.md`); its seed is the pass index of
the per-case seed layout. "AllenAI" is AllenAI's vla-evaluation-harness, the leaderboard harness
(`../protocols/allenai-vla-eval.md`); its seed is the environment seed. Scores from different protocols do not
compare: the pi0.5, OpenVLA-OFT and FLUX-3 Action passes run each family's own policy settings.

Paper tables: I (base pi0.5 change per factor, with 40-task intervals), IV (all scores), Va and Vb (scores per factor,
with case-level intervals), VII (rewriters), X (gain check). `pi05-base-gpt-lp` is base pi0.5 behind the same
rewriter as pi0.5-Foursquare; the paper reports no number from it.

Two pairs of files are two passes of one model, which the paper pools where it gives a single number (Tables Va, Vb,
I and X): `pi05-foursquare-gpt-pass0-lp` with `pi05-foursquare-gpt-pass1-lp`, and `pi05-base-pass0-lpp` with
`pi05-base-pass1-lpp`. `MANIFEST.json` lists them under `pooled`.

1,375 LIBERO-Plus-Plus Sensor Noise cases have the same `case_id` as a LIBERO-Plus case: same task, instruction and
noise level, a different start arrangement of the objects. They are the near-copies that row (b) of Table X drops.

## Scripts

`recompute.py` (standard library only) prints each file's seven-axis mean, total and per-factor rates with 95 %
intervals, then the pooled rows; `--interval normal` gives the intervals of Tables Va and Vb, and `--pair A B` a
paired difference on the cases both files hold.

    python3 results/recompute.py
    python3 results/recompute.py --interval normal
    python3 results/recompute.py --pair pi05-foursquare-gpt-lpp pi05-base-pass0-lpp

`task_bootstrap.py` reproduces the paper's 40-task bootstrap intervals (10,000 resamples, seed 20261112) from these
files alone: the score intervals of the Discussion, Table X, the last column of Table I, the per-factor changes of the
first Results paragraph and the OpenVLA-OFT+ comparisons. It refuses to run if a point estimate differs from the paper.

    OMP_NUM_THREADS=1 uv run --no-project --with numpy python results/task_bootstrap.py

## FLUX-3 Action notice

`flux3-lp-data-only-lp` and `flux3-data-lp` are results of fine-tunes of FLUX-3 Action
(`black-forest-labs/flux-3-action-base`), licensed under the FLUX Kommunity License v1.0, fine-tuned and evaluated for
non-commercial research only. Under section 4.b of that licence, results of the FLUX Model or of a Derivative may not
be used to improve any other artificial intelligence model that performs a function similar to a FLUX Model or
Derivative.
