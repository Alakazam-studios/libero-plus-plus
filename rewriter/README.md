# The instruction rewriter of π0.5-Foursquare

π0.5-Foursquare runs its policy behind a test-time instruction rewriter. Before a pass, a language model rewrites
each benchmark instruction once, and the policy acts on the rewrite. This folder holds the rewriter's rulebook, the
exact system prompt, and the five rewrite tables that the paper's passes read (paper Section III, Appendix A,
Tables IV, Vb and VII).

| File | What it holds |
|---|---|
| `system-prompt.txt` | The exact system prompt, as sent: no final newline. sha256 `b572e82c2677a6b4a4400dc2302fe127d9c549f8d76f3333be60b0fdb1ce9a94` (paper Figure 3). |
| `rules-v1.md` | The rulebook the prompt is built from: its provenance, the vocabulary and the 9 rules. |
| `table-gpt6-astra-libero-plus.json` | GPT-6 Astra rewrite of each of the 10,030 LIBERO-Plus test cases. |
| `table-gpt6-astra-libero-plus-plus.json` | GPT-6 Astra rewrite of each of the 10,000 LIBERO-Plus-Plus cases. |
| `table-qwen38-libero-plus.json` | Qwen3.8-2.4T-A95B rewrite of each of the 10,030 LIBERO-Plus test cases. |
| `table-qwen38-libero-plus-plus.json` | Qwen3.8-2.4T-A95B rewrite of each of the 10,000 LIBERO-Plus-Plus cases. |
| `table-qwen35-9b-libero-plus.json` | Qwen3.5-9B rewrite of each of the 10,030 LIBERO-Plus test cases. |
| `MANIFEST.json` | Per table: its set, case count, rewriter settings and the two hashes below. |
| `SHA256SUMS` | The sha256 of every file above except this README. |

Each table is `{"_doc": "...", "rewrites": {"<suite>/<case name>": "<rewrite>"}}`. The keys are the `case_id` values
of `results/`. The policy receives `rewrites[case_id]` in place of the case's own instruction.

## The prompt

The system prompt has four parts (paper Figure 3):

1. An opening line: the task is to rewrite instructions for a robot arm on a tabletop.
2. Nine rules for turning an instruction into one plain, imperative instruction.
3. A vocabulary of 48 entries (68 distinct words): the object, action and position words of the 40 LIBERO training
   instructions. It is a word list, never the 40 sentences, and it holds no mapping onto them.
4. A closing line fixing the output format.

Rule 2 removes the trailing file-name text that LIBERO-Plus appends to its instructions. Outside the language factor,
all 8,493 LIBERO-Plus test case instructions end with text such as `table 1` or `view 0 0 100 0 0 initstate 3`,
because the benchmark code derives `task.language` from the case's file name (LIBERO-Plus issue #64,
https://github.com/sylvestf/LIBERO-plus/issues/64). The rule names that pattern ("any trailing text that reads like a
file name or parameters"), never a test instruction.

The rulebook was written from the rewording categories, the training vocabulary and published patterns, and tuned on
paraphrases of the 40 training tasks only. A check run before any evaluation found 0 of the rulebook's 20 quoted
phrases and 0 of its vocabulary entries matching any LIBERO-Plus language test instruction (paper Appendix A).

## How the tables were made

- One fresh call per case. The system message is `system-prompt.txt`. The only user message is the case's own
  instruction, as the benchmark code builds it (`task.language`). No image, no history.
- The reply is cleaned in this order: strip surrounding quotes, strip a final period, lowercase. Nothing else.
- The tables were made once, before evaluation. Evaluation passes read the table and never call a language model.

| Rewriter | Settings |
|---|---|
| GPT-6 Astra | OpenAI (ChatGPT), default settings |
| Qwen3.8-2.4T-A95B | OpenRouter `qwen/qwen3.8-2.4t-a95b-20260812`, provider Alibaba, no fallbacks, reasoning effort xhigh, model-default sampling, seed 0, max_tokens 16384 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, local weights in bf16, thinking off (`enable_thinking: false`), greedy (temperature 0), at most 64 new tokens |

A new call can return another rewrite than the table holds, GPT-6 Astra's above all. The paper's scores were
measured with these tables, not with new calls.

## Table hashes

The `rewrites` object of each table is byte-for-byte the one the evaluation passes read. Only `_doc` was rewritten
for release, so the file hashes changed. Two hashes tie each file to the passes:

- `rewrites_canonical_sha256`: the sha256 of the `rewrites` object alone, serialised with sorted keys, no spaces and
  UTF-8. It does not depend on `_doc` or on the file's layout.
- `source_table_sha256`: the sha256 of the file the passes read. The paper and the result files name tables by its
  first 8 hex digits.

| File | Cases | `rewrites` canonical sha256 | Source table sha256 |
|---|---|---|---|
| `table-gpt6-astra-libero-plus.json` | 10,030 | `47c806c330cab681e17780dba413a4e3253dbf36820ab5987c99e5204e1b0b63` | `054af642` |
| `table-gpt6-astra-libero-plus-plus.json` | 10,000 | `20c34728d1f2420cba2ea7010cf2d71c5d87d901127fac4b8d8b8897558ec1b3` | `3dc2686a` |
| `table-qwen38-libero-plus.json` | 10,030 | `9718f50d45cd7abb7cac9b15ce6f88142c7b39085a46e3e60c03dc150d4df9bf` | `1c1291ee` |
| `table-qwen38-libero-plus-plus.json` | 10,000 | `3ab7cfa577b3047958167b4f77f990eef9327a9aec726027046a81b5c2c99eaf` | `3c890fcd` |
| `table-qwen35-9b-libero-plus.json` | 10,030 | `1da62ee173c72d6dd33fe9ad08815b1a973dbb615c5f1f99c713f2e91bacb804` | `4105210e` |

## Checks

From this folder:

```
sha256sum -c SHA256SUMS
python3 -c "import hashlib,json,sys;[print(hashlib.sha256(json.dumps(json.load(open(f))['rewrites'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),f) for f in sys.argv[1:]]" table-*.json
```

The second command prints the canonical hashes of the table above, which `MANIFEST.json` also lists.

## Running the rewriter on new instructions

Send `system-prompt.txt` as the system message and the raw instruction as the only user message, one fresh call per
instruction, then clean the reply as above. The vocabulary is the word list of the 40 LIBERO training instructions,
so a task outside them needs its words added to the vocabulary.

## Licence

The tables are model outputs that we release under the Apache License 2.0 with the rest of this repository. The
rewrites of the language cases of LIBERO-Plus are derived from the benchmark's language test instructions; `NOTICE`
gives the terms of every third-party work.
