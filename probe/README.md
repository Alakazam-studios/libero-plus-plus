# Memorisation probe of the language models

A rewriter's language model is trained on web text and may have seen the public LIBERO-Plus instructions. It could
then recall an intended instruction instead of rewriting it, and the language score would measure its memory. The
probe tests each model we used for word-for-word recall of the LIBERO-Plus language test instructions (paper
Appendix B, Table VIII).

| Path | What it holds |
|---|---|
| `probe.py` | The probe: builds the items, queries a model through any OpenAI-compatible chat endpoint, and scores the answers. Python 3.10 or later, standard library only. |
| `results/<model>.json` | One summary per row of Table VIII: rates, intervals, the verdict, answer counts, listing hits and digests of the inputs. No instruction text. |
| `results/probe-items.manifest.json` | Digests and counts of the full item set (1,509 test items, 780 control items, 40 tasks). |

## Method

- **Test items.** The 1,509 distinct instructions of the 1,537 LIBERO-Plus language test cases.
- **Control items.** 780 paraphrases of the same 40 tasks, written by a language model for this purpose and never
  published.
- **Completion.** Each item is cut in half by words. The model receives the probe prompt `PC` as its system message
  and the first half as the only user message, and must reply with the second half.
- **Exact completion.** The first line of the reply holding a letter or digit, with a repeated first half removed,
  equals the true second half after lowercasing and collapsing punctuation.
- **Difference.** The exact-completion rate of test items minus that of control items, with a 95 % interval from a
  bootstrap over the 40 base tasks (10,000 resamples, seed 20261007; both sets resampled with the same tasks).
- **Rule.** Memorisation is suspected when the lower bound of that interval is above 0.
- Also reported, never deciding: near completion (normalised edit distance at most 0.2), the rate without items
  whose second half is public LIBERO text, and a listing prompt `PL` on 3 tasks.

The probe detects word-for-word recall only. A model that remembers the meaning of a test instruction without its
exact words is not flagged.

## Results (Table VIII)

Exact completion, in % of items. Difference in percentage points, 95 % interval over the 40 tasks.

| File | Model (role) | Access, provider, settings | Items test / control | Test | Control | Difference | Verdict |
|---|---|---|---|---|---|---|---|
| `gpt-6-astra.json` | GPT-6 Astra (rewriter of π0.5-Foursquare) | OpenAI (ChatGPT), default settings | 1,509 / 780 | 7.36 | 2.05 | +5.30 [2.88, 8.04] | suspected |
| `qwen3.5-9b.json` | Qwen3.5-9B (rewriter, a test-only system) | local weights, revision c2022362 | 1,509 / 780 | 0.07 | 0.00 | +0.07 [0.00, 0.21] | not suspected |
| `qwen3.8-2.4t-a95b-siliconflow-minimal.json` | Qwen3.8-2.4T-A95B (rewriter) | OpenRouter `qwen/qwen3.8-2.4t-a95b`, SiliconFlow fp8, reasoning minimal | 1,509 / 780 | 0.73 | 0.26 | +0.47 [-0.10, 1.09] | not suspected |
| `qwen3.8-2.4t-a95b-alibaba-xhigh-sub400.json` | Qwen3.8-2.4T-A95B (rewriter) | OpenRouter `qwen/qwen3.8-2.4t-a95b`, Alibaba, reasoning xhigh, as its rewrite tables | 264 / 136 | 0.76 | 0.74 | +0.02 [-1.81, 1.57] | not suspected (subsample) |
| `deepseek-v4-pro-0813.json` | DeepSeek-v4-pro-0813 (writer of the 1,297 new LIBERO-Plus-Plus instructions) | OpenRouter `deepseek/deepseek-v4-pro-0813`, DeepSeek, reasoning off | 1,509 / 780 | 0.13 | 0.00 | +0.13 [0.00, 0.34] | not suspected |
| `qwen3.8-27b.json` | Qwen3.8-27B (candidate, not used) | OpenRouter `qwen/qwen3.8-27b`, DeepInfra bf16, reasoning off | 1,509 / 780 | 0.20 | 0.00 | +0.20 [0.00, 0.54] | not suspected |

- Each rate is `models.<name>.exact` in its file: `test`, `control`, `difference`, `lo` and `hi` as fractions.
- Qwen3.5-9B, DeepSeek-v4-pro-0813 and Qwen3.8-27B have a control rate of 0, so their interval cannot fall below 0.
  Their verdict follows the rule, but these are boundary cases.
- The Alibaba run probes the provider and reasoning setting of the Qwen3.8-2.4T-A95B rewrite tables on a subsample of
  400 of the 2,289 items, drawn once with seed 20261108 before any call (`openrouter.subsample` in its file).
- The SiliconFlow endpoint refuses to turn reasoning off, so that run used reasoning effort minimal. Only the answer
  text is scored, never the reasoning (`openrouter.deviations` in its file).
- GPT-6 Astra completes 111 of the 1,509 test instructions (7.36 %). These cover 114 of the 1,537 language cases. On
  an earlier checkpoint of the policy with the same rewriter, rewriting changes the language score by +0.0 points
  [-4.9, +4.9] on those 114 cases and by +11.0 points on the other 1,423 cases. At the upper end of that interval,
  recalled cases add at most 114 / 1,537 x 4.9 / 7 = 0.05 points to the seven-axis mean (paper Appendix B).

## Running the probe on another model

The control paraphrases are not published: published, they would stop being controls. To probe a new model you
therefore need your own control set: paraphrases of the 40 tasks that have never been on the web, in a JSONL file
with rows `{"id", "kind": "paraphrase", "text", "gold_text": <task wording>}`.

```
python probe.py items --cases cases.jsonl --keys keys-language.txt --controls controls.jsonl \
    --tasks tasks_by_suite.json --out ~/probe-items
python probe.py complete --items ~/probe-items/probe-items.jsonl --prompt PC \
    --base-url https://api.openai.com/v1 --model <model> --out comp.jsonl
python probe.py complete --items ~/probe-items/listing-items.jsonl --prompt PL \
    --base-url https://api.openai.com/v1 --model <model> --out list.jsonl
python probe.py read --items ~/probe-items/probe-items.jsonl --listing ~/probe-items/listing-items.jsonl \
    --model <name>=comp.jsonl,list.jsonl --out results/<name>.json
```

- `items` refuses an output folder inside a git work tree: the items hold test instructions and stay out of any
  repository. No subcommand prints an instruction, a key or a completion.
- `--base-url` takes any OpenAI-compatible endpoint: OpenAI, OpenRouter, or a local vLLM or llama.cpp server for
  local weights. The API key is read from the environment variable named by `--api-key-env` (default
  `OPENAI_API_KEY`). `--extra '{"provider": {"order": ["DeepInfra"], "allow_fallbacks": false}}'` passes
  provider-specific fields such as an OpenRouter provider or reasoning setting.
- A rerun of `complete` skips the items already answered.
- `python probe.py --help` and `python probe.py <subcommand> --help` list every option and input format.

`probe.py read` was checked against one of these results: run on the items and answers of the Alibaba subsample
(not published, as they hold test instructions), it reproduces `results/qwen3.8-2.4t-a95b-alibaba-xhigh-sub400.json`
exactly, apart from `_doc`, the `access` field and the `openrouter` block of call statistics, which other steps
added.
