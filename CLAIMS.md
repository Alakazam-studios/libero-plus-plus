# Claims and their evidence

Every table and figure of *LIBERO-Plus-Plus: A supplemental test set for LIBERO-Plus*, and the numbers its text
states, mapped to the file and the command of this repository that reproduce them. Commands run from the repository
root with Python 3.10 or later.

```
python3 results/recompute.py                       # R:  scores, factor rates, Wilson intervals, pooled rows
python3 results/recompute.py --interval normal     # RN: the brackets of Tables Va and Vb
python3 results/recompute.py --pair A B            # RP: paired difference of two passes on the same cases
OMP_NUM_THREADS=1 uv run --no-project --with numpy python results/task_bootstrap.py   # TB: intervals over the 40 tasks
```

`recompute.py` checks each per-case file against `results/MANIFEST.json` before reading it. `task_bootstrap.py`
refuses when a point estimate differs from the paper. Status: **reproduced** means a command here prints the
number; **recorded** means the number is a count or setting held in a file here; **not reproducible here** means the
evidence is not in this release, with the reason.

## Tables

| Paper item | Numbers | Evidence | Status |
|---|---|---|---|
| Table I, case counts by source | 10,000 cases: 4,733 parametric, 1,550 unused files, 2,420 operators, 1,297 new text; per factor as printed | `generator/` (the build that draws them) and its README; the frozen case list pinned in `protocols/README.md` | recorded |
| Table I, last column | base π0.5, LIBERO-Plus-Plus minus LIBERO-Plus per factor, e.g. robot start +3.13 [+0.32, +6.16], language -4.37 [-8.74, -0.44], seven-axis mean +0.04 [-1.23, +1.28] | TB, section "Change LIBERO-Plus-Plus minus LIBERO-Plus", base π0.5 | reproduced |
| Table II, case counts | LIBERO-Plus 1,599 / 1,550 / 1,601 / 1,142 / 1,076 / 1,537 / 1,525 (10,030); LIBERO-Plus-Plus 1,588 / 1,548 / 1,597 / 1,138 / 1,076 / 1,533 / 1,520 (10,000) | R, the case counts `k / n` of `pi05-base-lp` and `pi05-base-pass0-lpp` | reproduced |
| Table II, distribution plots | camera angle and distance, start-pose offset, noise level, light change, background family, rewording type, layout shift and added objects | `generator/` and its reference gates (`gates-reference.json`, `language-gates-reference.json`) | recorded |
| Table III, training data | 14,347 demonstrations (2,238,036 frames); 6,480 recovery clips (648,000 frames); 1,600 re-rendered demonstrations (270,685 frames), 145,606 kept (53.8 %); stage shares 77.5 / 22.5 and 44.5 / 22.5 / 33.0 % | `training-data/` (`recovery-clips/`, `camera-render/`, `encoder-stage/stage2-sampling.json`) and their READMEs | recorded |
| Table IV, our harness | every seven-axis mean and total, e.g. π0.5-Foursquare 93.51 / 93.33 and 93.59; base π0.5 85.71 and 85.64 / 85.88 | R, one block per file of `results/` (the files whose `paper_tables` in `results/MANIFEST.json` name Table IV) | reproduced, 43 of 43 cells |
| Table IV, AllenAI | 93.29 / 93.07 and 93.27 (GPT-6 Astra); 93.17 / 93.21 and 93.47 (Qwen3.8-2.4T-A95B) | R, files `*-allenai-s7-*` and `*-allenai-s8-*`; harness in `protocols/allenai-vla-eval.md` | reproduced |
| Table Va | factor rates and 95 % intervals of base π0.5, VLADrop and OpenVLA-OFT+ on both sets; base π0.5 on LIBERO-Plus-Plus is the pooled row of its two passes | RN | reproduced (100 % of cells) |
| Table Vb | the same for π0.5-Foursquare (LIBERO-Plus: pooled row of its two passes), OpenVLA-OFT+ with our data, and FLUX-3 Action | RN | reproduced (100 % of cells) |
| Table VI | five GPT-6 Astra rewrites of LIBERO-Plus test instructions | `rewriter/table-gpt6-astra-libero-plus.json`: each rewrite of the table is the value of its case, e.g. key `libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_table_1` | reproduced (5 of 5 rewrites) |
| Table VI, caption | outside the language factor, all 8,493 case instructions end with file-name text | the LIBERO-Plus benchmark code (issue #64, https://github.com/sylvestf/LIBERO-plus/issues/64); the instructions are not in this release | not reproducible here: the test instructions belong to LIBERO-Plus |
| Table VII | GPT-6 Astra 93.51 / 93.33 (ours), 93.29 / 93.07 (AllenAI); Qwen3.8-2.4T-A95B 93.37, 93.17 / 93.21; Qwen3.5-9B 92.91 | R, files `pi05-foursquare-gpt-*-lp`, `pi05-foursquare-qwen38-*-lp`, `pi05-foursquare-qwen35-9b-lp`; tables in `rewriter/` | reproduced |
| Table VIII | test and control exact-completion rates, differences and 95 % intervals of six probe runs | `probe/results/<model>.json`, field `models.<name>.exact`; mapping in `probe/README.md` | reproduced (rates and intervals equal to 2 decimals) |
| Table IX | the 12 decisions that read a LIBERO-Plus test score | our development records | not reproducible here: a record of our process, not a measurement |
| Table X | (a) +7.71, +7.83, difference +0.12 [-1.19, +1.42]; (b) +7.19, +7.41, +0.22 [-1.27, +1.76] | TB, section "Gain check (Table X)" | reproduced |

## Figures

| Paper item | Numbers | Evidence | Status |
|---|---|---|---|
| Figure 1 | factor rates of base π0.5, OpenVLA-OFT+ and VLADrop on both sets, with 95 % intervals over cases | R or RN, the same files as Table Va | reproduced |
| Figure 2 | 85.71, then +2.23 (LIBERO-Plus training data), +1.67 (recovery clips), +2.56 (rewriter), +1.25 (re-rendered views and LoRA), 93.42 | first step: RP `pi05-lp-data-only-lp pi05-base-lp` (+2.23); ends: R, `pi05-base-lp` and the pooled π0.5-Foursquare row | partly reproduced: the passes after the recovery clips and after the rewriter, without the camera stage, are not in `results/` |
| Figure 3 | the rewriter's system prompt | `rewriter/system-prompt.txt`, sha256 `b572e82c2677a6b4a4400dc2302fe127d9c549f8d76f3333be60b0fdb1ce9a94` | reproduced (`cd rewriter && sha256sum -c SHA256SUMS`) |

## Numbers in the text

| Where | Number | Evidence | Status |
|---|---|---|---|
| Abstract, Introduction, Conclusion | 85.71 % to 93.42 % on LIBERO-Plus; 85.76 % to 93.59 % on LIBERO-Plus-Plus; +7.71 and +7.83 | R (`pi05-base-lp`, pooled rows, `pi05-foursquare-gpt-lpp`); TB gain check | reproduced |
| Abstract, Results, Conclusion | three public models within 1.2 points of their seven-axis mean | TB, seven-axis mean changes +0.04, +1.20, +0.30 | reproduced |
| Results, first paragraph | 14 of 21 factor changes within their interval; the seven others named | TB, the "excludes 0" marks of the three models | reproduced |
| Results, leaderboard | 93.18 % (mean of 93.29 and 93.07), +0.78 points over 92.4 % (RoboHarness, read 2026-11-13); Qwen 93.19 % | R, AllenAI files; the leaderboard value is the AllenAI leaderboard page | reproduced (our scores); recorded (leaderboard) |
| Results, OpenVLA-OFT+ | +7.17 [3.91, 10.09]; robot start +55.3 [51.0, 59.6], 32.6 % to 87.9 %; light -8.8 [-17.9, -1.0]; data alone +6.55 [4.22, 8.80]; rewriter +0.62 [-1.82, +2.94]; robot start +7.0, camera -2.8, language +5.4 | TB, section "OpenVLA-OFT+ on LIBERO-Plus-Plus" | reproduced |
| Results, FLUX-3 Action | 81.94 % to 82.52 %, +0.57; robot start +12.7; background -6.2 | RP `flux3-data-lp flux3-lp-data-only-lp` (point estimates) | point estimates reproduced; the intervals over the 40 tasks [-3.00, +4.08], [8.1, 17.1] and [-12.2, -0.6] are not printed by a script here |
| Methods, Appendix A | prompt in 4 parts; vocabulary of 48 entries and 68 distinct words; rule 2 and issue #64 | `rewriter/rules-v1.md`, `rewriter/system-prompt.txt`, `rewriter/README.md` | recorded |
| Methods, Appendix A | 0 of 20 quoted phrases and 0 vocabulary entries match a test instruction; 1,478 tuning paraphrases | our development records; the test instructions are not in this release | not reproducible here |
| Methods, LIBERO-Plus-Plus construction | 1,297 instructions by DeepSeek-V4-Pro, 236 unused LIBERO-Plus rewordings; 1,375 noise cases that differ from a test case only in their start arrangement; 8,625 strictly new | `generator/`; TB counts the 1,375 near-copies (cases whose `case_id` is also a LIBERO-Plus `case_id`) | recorded; 1,375 reproduced |
| Methods, camera views | the 10 degree filter removes 46.2 % of frames | `training-data/camera-render/` (270,685 rendered, 145,606 kept) | recorded |
| Methods, Appendix B | GPT-6 Astra 7.36 % (111 of 1,509) against 2.05 % of 780 controls; Qwen3.8-2.4T-A95B 0.73 % against 0.26 % | `probe/results/gpt-6-astra.json`, `probe/results/qwen3.8-2.4t-a95b-siliconflow-minimal.json` | reproduced |
| Methods, Appendix B | on 114 recalled language cases, +0.0 [-4.9, +4.9] against +11.0 on 1,423 others; at most 0.05 points | measured on an earlier checkpoint of our policy, whose passes are not in `results/` | not reproducible here |
| Appendix B | language gain +10.05 (two LIBERO-Plus passes pooled), +10.61 [+8.79, +12.42] (first pass), +10.99 (LIBERO-Plus-Plus) | RP `pi05-foursquare-gpt-pass0-lp pi05-base-lp` (+10.61 and its interval); R language counts of the pooled rows (+10.05 = 96.19 - 86.14; +10.99 = 92.76 - 81.77) | reproduced, except the interval [+9.14, +12.85] of +10.99 |
| Discussion | interval over the 40 tasks [91.04, 95.41] (about ±2.2 points; ±3.2 for base π0.5) | TB, section "Scores" | reproduced |
| Discussion | interval over cases of about ±0.4 points | R, seven-axis intervals of the two π0.5-Foursquare passes ([93.04, 93.99] and [92.85, 93.81]) | reproduced |
| Discussion | another policy seed changes a fixed checkpoint's score by 0.20 points (standard deviation) | our development records | not reproducible here |
| Discussion, Appendix C | at least 94 scored passes and 12 decisions on the LIBERO-Plus test set | our development records (Table IX) | not reproducible here |
