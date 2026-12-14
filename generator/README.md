# LIBERO-Plus-Plus generator

This folder holds the code that built LIBERO-Plus-Plus, a new test set of 10,000 LIBERO-Plus cases, and the table that
pins its exact bytes. LIBERO-Plus-Plus uses the 40 LIBERO tasks and the 7 LIBERO-Plus perturbation factors. Each
factor's magnitudes are drawn in the same bins as the LIBERO-Plus test set, with new values.

## What is here

| File | What it does |
|---|---|
| `materialize.py` | Reconstructs the exact 10,000-case LIBERO-Plus-Plus set locally from a LIBERO-Plus checkout (`4976dc30`) plus `release-data/`, and verifies every case against `cases-hashes.jsonl.gz` (10,000 / 10,000 SHA-256 match). |
| `release-data/` | Compact reconstruction bundle (1.55 MB total, zero upstream LIBERO-Plus files): `cases.jsonl.gz` (`ea82d122`), `table.jsonl.gz` (`72c90edd`), `bddl-patches.jsonl.gz` (3,717 line-edit patches against the 40 MIT base LIBERO tasks), and `layout-inits.tar.gz` (1,103 simulator-settled MuJoCo initial state arrays). |
| `cases-hashes.jsonl.gz` | The per-case hash table of the frozen set (10,000 rows, 1,237,103 bytes, sha256 `8dfed229d4c04116724fb0c8d72ed6818e093280aee7bc15e87cad88c965637c`). |
| `verify_hashes.py` | Checks local case files against the hash table and reports per source. |
| `make_hashes.py` | Writes the hash table from a frozen package (`freeze.py` output). It refuses a package whose pins differ. |
| `assets_listing.py` | Writes the central-directory listing of the pinned LIBERO-Plus `assets.zip`, read by HTTP range. |
| `unused_pool.py` | Audits the BDDL files the LIBERO-Plus authors ship but no test case uses (the "pool"). |
| `gates.py` | Computes the test set's aggregate reference (bins, shares, quotas, null bounds) and gates a built set. |
| `gates-reference.json` | Output of `gates.py reference`: aggregates of the 10,030 LIBERO-Plus test cases. |
| `language.py` | Places the language cases: the authors' clean unused rewordings first, then writer outputs. |
| `language_writer.py` | Calls the writer (DeepSeek V4 Pro through OpenRouter) and the validity judge. |
| `language_gates.py` | Language gates: text statistics, a two-sample classifier, and a behaviour check. |
| `language-gates-reference.json` | Output of `language_gates.py reference`: aggregates of the 1,537 test language cases. |
| `build.py` | Draws a set: parametric camera, robot and noise cases, pool and operator cases, the roster, the blind gate. |
| `finalize.py` | Replaces the layout cases that failed the simulator preflight with passing candidates. |
| `freeze.py` | Packages a finished draw: roster, task table, files tree, manifest, licence state, checks. |
| `paths.py` | Reads the environment variables below. Every module takes its folders from here. |
| `test_*.py` | Unit tests and must-fail tests. Tests that need data skip with a reason when it is absent. |

The two reference files hold aggregate statistics only. A scan against the 10,030 LIBERO-Plus test cases found 0 case
names and 0 instruction texts of the language factor in either file. Their only task names are the 40 public LIBERO
base tasks.

## The hash table

One JSON row per case, sorted by `(key, classification_id)`, canonical JSON, gzip `mtime` 0. Schema
`libero-plus-plus-case-hashes/v1`. Fields:

- `schema`, `key` (`<suite>/<case name>`), `suite`, `classification_id`, `axis` (one of the 7 factors), `source`.
- `bddl`: `relpath` and `sha256` of the case's BDDL file.
- `init`: `relpath` and `sha256` of its initial-state file, and `row`, the row of that file the episode starts from.
- `roster_row_sha256`, `table_row_sha256`: sha256 of the canonical JSON of the case's roster row and task-table row.

The table holds no instruction text. A case key holds the file name of its BDDL, and a LIBERO-Plus file name holds
the base task's name.

Cases per factor and source:

| Factor | Cases | Parametric | Unused files (pool) | Operators (extended) | New text (writer) |
|---|---|---|---|---|---|
| Camera Viewpoints | 1,588 | 1,588 | | | |
| Robot Initial States | 1,548 | 1,548 | | | |
| Sensor Noise | 1,597 | 1,597 | | | |
| Light Conditions | 1,138 | | 542 | 596 | |
| Background Textures | 1,076 | | 355 | 721 | |
| Language Instructions | 1,533 | | 236 | | 1,297 |
| Objects Layout | 1,520 | | 417 | 1,103 | |
| All | 10,000 | 4,733 | 1,550 | 2,420 | 1,297 |

- Parametric: camera, robot start and noise values drawn from the authors' parameter ranges, on the base BDDL.
- Pool: files the LIBERO-Plus authors ship that no test case uses.
- Extended: new BDDL files made with the authors' own operators (more distractors, larger object shifts, a shipped
  light rig or background placed on a task that has no file with it).
- Writer: new instructions written by DeepSeek V4 Pro.
- 1,375 Sensor Noise cases share a name with a test case and differ in the start row. Join results on
  `(key, classification_id)`, never on the name.

## Reconstructing the exact 10,000-case set

No unlicensed upstream LIBERO-Plus files are redistributed in this repository. Anyone with a local checkout of
`sylvestf/LIBERO-plus` at commit `4976dc30` reconstructs the **exact same 10,000-case frozen set** byte for byte in
one command:

```
python3 materialize.py --libero-plus "$LIBERO_PLUS_REPO" --out ./lpp-v1
```

This applies the 3,717 minimal BDDL patches in `release-data/bddl-patches.jsonl.gz` (1,297 DeepSeek V4 Pro language
instructions, 721 background edits, 596 light edits, 1,103 layout coordinate edits) to the 40 MIT-licensed base LIBERO
tasks inside your local checkout, extracts the 1,103 simulator-settled MuJoCo layout initial states from
`release-data/layout-inits.tar.gz`, copies `cases.jsonl.gz` (`ea82d122`) and `table.jsonl.gz` (`72c90edd`), and verifies
all 10,000 cases against `cases-hashes.jsonl.gz` (`8dfed229`). Pass `--copy-upstream` to also copy the remaining 6,283
unchanged upstream files into `./lpp-v1/files/`.

You can also run the standalone verifier directly:

```
python3 verify_hashes.py --roots ./lpp-v1/files "$LIBERO_PLUS_REPO/libero/libero"
```

Measured verification breakdown:

| Source | Cases | From LIBERO-Plus checkout alone | After `materialize.py` |
|---|---|---|---|
| parametric | 4,733 | 4,733 | 4,733 |
| pool | 1,550 | 1,550 | 1,550 |
| extended | 2,420 | 0 | 2,420 |
| writer | 1,297 | 0 | 1,297 |
| All | 10,000 | 6,283 | 10,000 |

## Pins and dependencies

- LIBERO-Plus source: https://github.com/sylvestf/LIBERO-plus at `4976dc30028e805ff8094b55501d532c48fec182`.
- LIBERO-Plus assets: https://huggingface.co/datasets/Sylvest/LIBERO-plus at
  `dd2bd61b7d9a6fef1abc52d606e983b41886a149` (`assets.zip`, 6,395,849,578 bytes).
- Python 3.12 for the authors' BDDL parser: `bddl==1.0.1`, `future`, `numpy`, `defusedxml`, `rapidfuzz`,
  `pulp==2.9.0`; `scikit-learn` and `scipy` for the language gates; `pytest` for the tests.
- Simulator, only for the layout preflight that settles the extended layout cases' start states: `mujoco==3.2.3` and
  robosuite. The evaluation harness pins `robosuite==1.4.1`. The licence record that `freeze.py` writes names
  `robosuite==1.4.0` for the preflight states. Which of the two versions the preflights ran is not confirmed. Nothing
  else in this folder starts a simulator.

Every command below runs with:

```
uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml \
  --with rapidfuzz --with pulp==2.9.0 --with scikit-learn --with scipy python <script> ...
```

## Environment variables

| Variable | Default | What it holds |
|---|---|---|
| `LIBERO_PLUS_REPO` | `./LIBERO-plus` | The LIBERO-Plus checkout at the pin. |
| `LPP_WORK_DIR` | `./lpp-work` | Draws, the writer's request cache (`writer/`), fetched scene XMLs (`xml-cache/`). |
| `LPP_POOL_DIR` | `$LPP_WORK_DIR/pool` | `unused_pool.py --out`: `pool.jsonl`, `unused_stems.txt`, `xml/`, `assets_listing.json`, and the training text it compares (`lang_train/`, `hf/tasks.jsonl`). |
| `LPP_TEST_CATALOG` | `$LPP_WORK_DIR/test-catalog.jsonl` | One JSON row per LIBERO-Plus test case (`key`, `case_name`, `suite`, `task`, `axis`, `difficulty`, `bddl`, `initial_state`, `instruction`, `classification`). Only the reference commands, the pool audit and the gate read it. A draw never does. |
| `OPENROUTER_API_KEY` | none | The writer's API key, read from the environment only. |
| `LPP_DRAW_DIR` | `$LPP_WORK_DIR/draw-v16b` | Tests only: a finished draw, to check that freezing it gives the published pins. |

## Regenerating the set

The builder is blind to the test set. `build.py` reads the reference files (aggregates), the authors' code and
assets, the 40 base BDDLs and the 2,720 unused BDDLs. It never reads a test case. The gates and the copy check read
test metadata (never an outcome) and return verdicts only.

1. Get the pinned LIBERO-Plus checkout and set `LIBERO_PLUS_REPO`.
2. Write the assets listing. It is read from the pinned URL by range requests, or from a local copy with `--zip`:
   `python assets_listing.py --out $LPP_POOL_DIR/assets_listing.json`.
3. Audit the pool: `python unused_pool.py --repo $LIBERO_PLUS_REPO --catalog $LPP_TEST_CATALOG --out $LPP_POOL_DIR
   --assets-listing $LPP_POOL_DIR/assets_listing.json --train-text $LPP_POOL_DIR/lang_train --authors-tasks
   $LPP_POOL_DIR/hf/tasks.jsonl`.
   - `--authors-tasks`: `meta/tasks.jsonl` of the authors' LeRobot release (Sylvest/libero_plus_lerobot).
   - `--train-text`: a folder of `.json`/`.jsonl` files holding the instructions your models trained on. A held-out
     rewording must be clear of all of them.
   - It writes `unused_stems.txt`: 2,720 stems at the pin (sha256 `2a2dfcdd...dfff5`, tested).
4. List the clean pool rewordings: `python gates.py pool --repo $LIBERO_PLUS_REPO --xml-root $LPP_POOL_DIR/xml
   --reference gates-reference.json --pool-jsonl $LPP_POOL_DIR/pool.jsonl --out $LPP_WORK_DIR/pool-fill.json
   --clean-stems-out $LPP_WORK_DIR/writer/test-clean-stems.json` (247 rewordings at the pin).
5. Optional: recompute the references with `gates.py reference` and `language_gates.py reference`. The shipped files
   are their outputs.
6. Draw: `python build.py --out $LPP_WORK_DIR/draw`. `python build.py --help` lists every option.
   - A draw leaves language slots open as writer requests. Write them with `python language_writer.py write --slots
     S.jsonl --out C.jsonl`, judge them with `python language_writer.py judge --items I.jsonl --out J.jsonl`, then
     redraw. Outputs collect in `$LPP_WORK_DIR/writer/candidates.jsonl` and `verdicts.jsonl`.
   - Each redraw takes the gate's refusals (`--refused`, `--prev-roster`, `--bump`). The attempt number moves the seeds
     of the refused slots only.
7. Settle the extended layout cases in the simulator (the layout preflight), then pick passing candidates for the
   failed slots: `python finalize.py --prev <draw> --cand <rounds> --failed failures.txt --passed <pass lists> --out
   <final draw> --bank <preflight outputs>`.
8. Freeze: `python freeze.py --draw <final draw> --out <package>`, then
   `python make_hashes.py --package <package> --out cases-hashes.jsonl.gz`.

A rerun does not give the same bytes for every case:

- Parametric and pool cases are seeded (`build.SALT`) and come from upstream files. All 6,283 verify against an
  upstream checkout.
- The writer is a sampled LLM, so new writer rounds give other texts.
- The extended layout start states come from simulator settles.
- The frozen draw (v16b) followed a series of redraws (v1 to v16b) after gate refusals and two preflight rounds.
  Their inputs are not distributed.

So `cases-hashes.jsonl.gz` is the reference: a package verifies if and only if every file matches it.

## The writer

- Model `deepseek/deepseek-v4-pro-0813` through OpenRouter, provider pinned to DeepSeek with no fallback,
  temperature 0, reasoning off, `max_tokens` 1,500. The run stops at 10 USD of metered spend.
- Template v8, sha256 `08f233d0dae3dbbb3cbfd90cf6184a479b34a7bc74c54eb9646e4f3843a4978a`
  (`python language_writer.py template` prints it).
- Every request is cached by the sha256 of its body under `$LPP_WORK_DIR/writer/raw/`. A rerun of the same request
  reads the cache and spends nothing.
- The prompt holds the base task's LIBERO instruction, the rewording type, the target magnitude bins and 12 of the
  authors' unused rewordings of other tasks as examples. It holds no test instruction.

## Design rules

The code cites these rules by number.

- R1. Match each factor's magnitude distribution to the test set's, in bins (camera angle and distance, joint offset,
  noise strength, light change, object displacement). Read only aggregate test metadata.
- R2. Light, background and layout come from the authors' unused files first. Check that they are not in the
  LIBERO-Plus training set, and look for a reason the authors left them unused.
- R3. Language comes from the authors' unused rewordings first. The writer fills only the gaps. Neither may be an
  exact or near copy (normalised Levenshtein distance at most 0.2) of any training or test instruction.
- R4. The writer is DeepSeek through OpenRouter.
- R5. The pool first, then extension with the authors' operators. Fill up to the test set's bin shares, never
  beyond: a harder set flatters a model as much as an easier one. Every case carries its source.
- R6. The rank check uses a frozen 2,000-case subset, stratified by factor, suite and task, drawn after the freeze.
- R7. Light first came from the pool only.
- R8. Base pi0.5 may not read more than 5.0 percentage points easier on the new camera or language cases than on the
  test set's. A larger difference makes a smaller gain on that factor inconclusive.
- R9. Light also fills from the authors' shipped light rigs (registered problem classes), up to the test set's
  shares, tagged as extended. This replaced R7's short light share.

## Gates

Matching gates (`gates.py check`, against `gates-reference.json`):

- Suite, task and factor counts hit the test set's cell quotas exactly (largest-remainder rounding to 10,000 cases).
- Each binned magnitude and category passes when its total variation distance to the test set's shares is at most the
  95th percentile of a null: 500 draws of 10,000 test cases with replacement, seed 20261107.
- R5: no bin share may exceed the test set's by more than its stored bound.
- Every magnitude stays inside the test set's range. Camera fields take the values the test set uses: H 1 to 359,
  V 0 or 15, S 115 to 200, R and E 0 or plus or minus 2 to 10 in steps of 2.
- The copy check refuses a case that repeats a test case: the same name and start row; the same task, camera, robot
  start, noise level and start row; the same BDDL bytes; or the same normalised instruction on the same task. R3 adds
  the near-copy rule for instructions.

Language gates (`language_gates.py`), each against the clean unused rewordings as the null (1,000 draws, seed
20261108, 95th percentile):

- Gate 2: word count, edit distance and out-of-vocabulary share (Kolmogorov-Smirnov distance) and rewording type mix
  (total variation distance), at the writer set's own task composition.
- Gate 3: a two-sample text classifier (character 2- to 4-grams, logistic regression, 5 folds, 200 repeats) separates
  writer text from task-matched test text. Its median AUC may not exceed the unused-versus-test median AUC plus that
  baseline's spread (95th percentile minus median).
- Gate 4: on a separate 300-case writer sample, each behaviour model (base pi0.5, and a pi0.5 fine-tuned on
  LIBERO-Plus demonstrations then a language stage) must score within 5.0 percentage points of its test rate at the
  sample's task and type mix. Per-type Wilson intervals are reported as flags and never refuse alone.
- Check 5: a blind read of 50 writer and 50 unused texts, shuffled, source hidden.

Every bound was fixed before any writer output was read.

## Tests

```
uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml \
  --with rapidfuzz --with pulp==2.9.0 --with scikit-learn --with scipy --with pytest python -m pytest
```

- With no data, the unit and must-fail tests run, and the data tests skip with the variable they need.
- `test_freeze.py` with `LPP_DRAW_DIR` freezes draw v16b and checks the three package pins and the published hash
  table sha256.
- `test_unused_pool.py` with `LIBERO_PLUS_REPO` checks `unused_stems.txt` against its recorded sha256.

## Licence state

- LIBERO-Plus: no LICENSE file at the pin, and no licence on the dataset card. Fetch it from upstream.
- The new BDDL and init files of the extended and writer cases are derived from LIBERO-Plus files. They are not
  distributed here. `freeze.py` writes a `LICENCE-STATE.json` into every package it makes.
- Writer instructions are model outputs under the provider's terms.
