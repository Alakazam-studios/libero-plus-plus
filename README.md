# LIBERO-Plus-Plus

A supplemental test set for LIBERO-Plus, and the code, data and per-case results of the paper *LIBERO-Plus-Plus: A
supplemental test set for LIBERO-Plus* (Alakazam, 2026).

LIBERO-Plus tests robot policies against seven perturbation factors on the 40 LIBERO tasks. It ships a training set
and a test set of 10,030 cases, but no validation set, so models are developed on the test set, which can inflate
their scores. LIBERO-Plus-Plus is a second test set of 10,000 cases on the same 40 tasks and seven factors:

- sampled from the aggregate distributions of the LIBERO-Plus test set (ranges, bins and counts);
- deduplicated against the LIBERO-Plus test cases (no repeated task and camera, or task and start pose; no
  instruction within 0.2 normalised Levenshtein distance of a test or training instruction);
- frozen and hashed before any model was scored.

Either set can serve for validation and the other for testing. We suggest validating on LIBERO-Plus and keeping
LIBERO-Plus-Plus as the test set. Scores on the LIBERO-Plus test set remain the ones comparable with past
submissions.

This repository also releases **π0.5-Foursquare**, our LIBERO-Plus entry: π0.5 fine-tuned on the LIBERO-Plus
training data, robot-start recovery clips and re-rendered camera views, behind an instruction rewriter. Its weights
are at https://huggingface.co/alakazamworld/pi05-foursquare.

## Results

All scores are in % of cases succeeded, one trial per case. The headline metric is the seven-axis mean: the
unweighted mean of the seven factor success rates. "Our harness" is the LIBERO-Plus evaluation code. "AllenAI" is the
vla-eval harness behind the AllenAI LIBERO-Plus leaderboard.

**Every model on both sets (paper Table IV), seven-axis mean.** A cell "a / b" gives two passes of the same model:
two policy seeds on our harness, environment seeds 7 and 8 on AllenAI.

| Model | LIBERO-Plus, our harness | LIBERO-Plus-Plus, our harness | LIBERO-Plus, AllenAI | LIBERO-Plus-Plus, AllenAI |
|---|---|---|---|---|
| π0.5-Foursquare (GPT-6 Astra rewriter) | 93.51 / 93.33 | 93.59 | 93.29 / 93.07 | 93.27 |
| π0.5-Foursquare, Qwen3.8-2.4T-A95B rewriter | 93.37 | 93.55 | 93.17 / 93.21 | 93.47 |
| π0.5, LIBERO-Plus training data only | 87.95 | 87.43 | -- | -- |
| Base π0.5 | 85.71 | 85.64 / 85.88 | -- | -- |
| OpenVLA-OFT+ | 81.07 | 82.27 | -- | -- |
| OpenVLA-OFT+ + our data + rewriter | 88.31 | 89.44 | -- | -- |
| OpenVLA-OFT+ + our data | -- | 88.82 | -- | -- |
| VLADrop | 82.56 | 82.86 | -- | -- |

- **The new set agrees on the seven-axis mean.** For the three public models, LIBERO-Plus-Plus minus LIBERO-Plus is
  +0.04 points [-1.23, +1.28] for base π0.5, +1.20 [-0.37, +2.71] for OpenVLA-OFT+ and +0.30 [-0.97, +1.59] for
  VLADrop (95 % intervals over the 40 tasks; paper Tables I and Va). Individual factors can move: layout is easier on
  LIBERO-Plus-Plus for all three models. Compare seven-axis means across the two sets, and single factors only within
  one set.
- **π0.5-Foursquare keeps its full gain on new cases.** It scores 93.42 % on LIBERO-Plus (two passes pooled) and
  93.59 % on LIBERO-Plus-Plus. Over base π0.5 (85.71 % and 85.76 %) that is +7.71 and +7.83 points, a difference of
  +0.12 [-1.19, +1.42]. Without the 1,375 near-copy noise cases the difference is +0.22 [-1.27, +1.76] (paper
  Table X).
- **Leaderboard.** On the AllenAI harness π0.5-Foursquare scores 93.18 % on LIBERO-Plus (mean of 93.29 and 93.07),
  0.78 points above the top entry of the AllenAI leaderboard (92.4 %, RoboHarness, read 2026-11-13). With the
  open-weight Qwen3.8-2.4T-A95B rewriter it scores 93.19 % (mean of 93.17 and 93.21).
- **Per factor (paper Table Vb).** π0.5-Foursquare on LIBERO-Plus / LIBERO-Plus-Plus: camera 89.6 / 91.1, robot start
  94.4 / 94.4, language 96.2 / 92.8, light 96.6 / 97.0, background 95.7 / 95.5, noise 96.0 / 95.1, layout 85.4 / 89.2.
- **Transfer.** Our training data and rewriter raise OpenVLA-OFT+ on LIBERO-Plus-Plus by +7.17 points [3.91, 10.09]
  (82.27 % to 89.44 %); our data alone gives +6.55 [4.22, 8.80]. FLUX-3 Action trained on our data does not change
  within its interval on LIBERO-Plus (81.94 % to 82.52 %), though its robot-start score rises by +12.7 points.
- **Rewriters (paper Table VII).** The same policy scores 93.51 / 93.33 with GPT-6 Astra, 93.37 with
  Qwen3.8-2.4T-A95B and 92.91 with Qwen3.5-9B on LIBERO-Plus, our harness.
- **Memorisation probe (paper Table VIII).** GPT-6 Astra completes 7.36 % of the first halves of LIBERO-Plus language
  test instructions against 2.05 % of unpublished controls: memorisation suspected. The instructions it recalls add at
  most 0.05 points to the seven-axis mean. The open rewriters and the writer of the new instructions are not
  suspected (Qwen3.8-2.4T-A95B: 0.73 % against 0.26 %).

`CLAIMS.md` maps every table and figure of the paper to the file and the command that reproduce it.

## Layout

| Folder | What it holds |
|---|---|
| `generator/` | The LIBERO-Plus-Plus builder, gates, verification hashes, and `materialize.py` + `release-data/` (reconstructs all 10,000 frozen cases byte for byte from a local LIBERO-Plus checkout without redistributing upstream files). |
| `protocols/` | The frozen case sets and the evaluation protocols of both sets. |
| `results/` | One per-case file per evaluation pass of the paper (`<model>-<set>.jsonl.gz`), `MANIFEST.json`, `recompute.py` (scores and case-level intervals) and `task_bootstrap.py` (intervals over the 40 tasks). |
| `training-data/` | The training data we added: the robot-start recovery clips (`recovery-clips/`), the re-rendered camera views (`camera-render/`) and the vision-encoder LoRA stage (`encoder-stage/`). |
| `rewriter/` | The rewriter's system prompt and rulebook, and the five rewrite tables the passes read. |
| `probe/` | The memorisation probe and its six summaries (paper Table VIII). |

Each folder has its own README.

## Quickstart

Python 3.10 or later. `recompute.py` and `probe.py` use the standard library only; `task_bootstrap.py` needs numpy.

```
python3 results/recompute.py
python3 results/recompute.py --interval normal
python3 results/recompute.py --pair pi05-foursquare-gpt-lpp pi05-base-pass0-lpp
OMP_NUM_THREADS=1 uv run --no-project --with numpy python results/task_bootstrap.py
(cd rewriter && sha256sum -c SHA256SUMS)
```

- The first command prints every pass's seven-axis mean, total and factor rates with Wilson intervals, and the two
  pooled rows. `--interval normal` gives the brackets of paper Tables Va and Vb.
- `recompute.py` checks every per-case file against the hashes in `results/MANIFEST.json` before it reads it.
- `task_bootstrap.py` reproduces every interval over the 40 tasks (Tables I and X, the Results text) and refuses if a
  point estimate differs from the paper.

## Running π0.5-Foursquare

```
hf download alakazamworld/pi05-foursquare model.safetensors assets/physical-intelligence/libero/norm_stats.json --local-dir pi05-foursquare
```

Load the folder with openpi's `pi05_libero` config, with 5 flow steps and 5 actions per query. For each case, give
the policy `rewrites["<suite>/<case name>"]` from `rewriter/table-gpt6-astra-libero-plus.json` (LIBERO-Plus) or
`rewriter/table-gpt6-astra-libero-plus-plus.json` (LIBERO-Plus-Plus) in place of the case's instruction. For new
instructions, call the rewriter with `rewriter/system-prompt.txt` (`rewriter/README.md`).

## Licence

The code, data and results in this repository are released under the Apache License 2.0 (`LICENSE`). `NOTICE` lists
the third-party works and their terms: LIBERO-Plus has no stated licence, the π0.5-Foursquare weights follow the Gemma
Terms of Use, and the FLUX-3 Action per-case scores may not be used to train or improve any AI model.
