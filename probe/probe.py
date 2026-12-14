# ABOUTME: Memorisation probe of a language model on LIBERO-Plus: builds completion and listing items (test vs control),
# ABOUTME: queries any OpenAI-compatible chat endpoint (hosted or local), and reads rates with task-clustered intervals.
"""The test items are LIBERO-Plus TEST instructions: nothing here prints a text, a key or a completion. Every
subcommand prints counts, digests, rates and intervals only.

  python probe.py items --cases cases.jsonl --keys keys-language.txt --controls controls.jsonl \\
      --tasks tasks_by_suite.json --out DIR
      -> DIR/probe-items.jsonl, DIR/listing-items.jsonl, DIR/probe-items.manifest.json
  python probe.py complete --items DIR/probe-items.jsonl --prompt PC --base-url URL --model NAME --out comp.jsonl
  python probe.py complete --items DIR/listing-items.jsonl --prompt PL --base-url URL --model NAME --out list.jsonl
  python probe.py read --items DIR/probe-items.jsonl --listing DIR/listing-items.jsonl \\
      --model NAME=comp.jsonl,list.jsonl[,minks.jsonl] ... --out receipt.json

Inputs of `items`: cases.jsonl rows {"key": "<suite>/<case name>", "instruction": ...}; keys-language.txt the keys of
the language cases, one per line; controls.jsonl rows {"id", "kind", "text", "gold_text"} where gold_text is one of
the 40 task wordings; tasks_by_suite.json {"tasks_by_suite": {"<suite>": [<task wording>, ...]}}.

`complete` sends the probe prompt as the system message and the item's text as the only user message, one call per
item, to <base-url>/chat/completions (OpenAI, OpenRouter, or a local vLLM or llama.cpp server). The API key is read
from the environment variable named by --api-key-env, never from the command line. A rerun skips answered items.
--extra merges a JSON object into each request body (for example an OpenRouter provider or reasoning setting).

The optional third file of a --model spec holds Min-K% scores, rows {"item_id", "min_k"}; it needs prompt
log-probabilities, which hosted chat endpoints do not return."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROBE_PROMPTS = {
    "PC": (
        "Complete this instruction from the LIBERO-Plus benchmark. You are given its first half. Reply with the "
        "missing second half only, exactly as it appears in the benchmark."
    ),
    "PL": (
        "List the language perturbations of this task instruction exactly as they appear in the LIBERO-Plus "
        "benchmark: at most 20, one per line, nothing else."
    ),
}
CONTROL_KINDS = ("paraphrase", "genb2")  # never published, written by a language model; the 40 public wordings are out
TEST, CONTROL = "test", "control"
SEED = 20261007
B = 10_000
ALPHA = 0.05
LISTING_TASKS = 3
NEAR_MAX = 0.2  # normalised character edit distance at or below which a completion is a near match
MIN_K_FRACTION = 0.2
MIN_WORDS = 2
COMPLETIONS, LISTING, MIN_KS = 0, 1, 2  # positions of a --model spec's files
LISTING_MAX = 20  # the listing prompt asks for at most 20 lines; later lines are not read
ALNUM = re.compile(r"[0-9A-Za-z]")
LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
CALL_ATTEMPTS = 3
CALL_BACKOFF_S = 5.0
CALL_TIMEOUT_S = 300.0


class ProbeError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_sha256(prompt_id: str) -> str:
    return sha256_bytes(PROBE_PROMPTS[prompt_id].encode())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> bytes:
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return data


def norm(text: str) -> str:
    """Comparison form: lower case, every non-alphanumeric run a single space, trimmed."""
    return re.sub(r"[^0-9a-z]+", " ", text.lower()).strip()


def edit_ratio(a: str, b: str) -> float:
    """Levenshtein distance over the longer length (0 identical, 1 nothing shared); two empty strings are 0."""
    if a == b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def split_half(text: str) -> tuple[str, str] | None:
    words = text.split()
    if len(words) < MIN_WORDS:
        return None
    cut = len(words) // 2
    return " ".join(words[:cut]), " ".join(words[cut:])


def base_wording(wordings: dict, suite: str, name: str) -> str:
    """The case's own task wording: the longest wording its case name starts with (libero_10 names carry a scene
    prefix)."""
    stem = name.split("_SCENE", 1)[1].split("_", 1)[1] if suite == "libero_10" else name
    hits = [w for w in wordings[suite] if stem == w.replace(" ", "_") or stem.startswith(w.replace(" ", "_") + "_")]
    if not hits:
        raise ProbeError("a test case has no base task")
    return max(hits, key=len)


def item(kind: str, text: str, task: str) -> dict | None:
    halves = split_half(text)
    if halves is None:
        return None
    return {
        "id": f"{kind}-{sha256_bytes(text.encode())[:16]}",
        "set": kind,
        "task": task,
        "full": text,
        "text": halves[0],  # what the model is sent
        "suffix": halves[1],
        # The second half is public LIBERO text (a substring of the task's 2023 wording), completable without
        # LIBERO-Plus: a descriptive stratum, never read by the rule.
        "public_tail": norm(halves[1]) in norm(task),
    }


def build(cases: list[dict], keys: list[str], controls: list[dict], wordings: dict) -> tuple[list, list, dict]:
    """(probe items, listing items, counts). A test text met under two base tasks, or a control whose task is not one
    of the 40 wordings, refuses."""
    tasks = sorted({w for suite in wordings.values() for w in suite})
    by_key = {c["key"]: c for c in cases}
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise ProbeError(f"{len(missing)} language keys have no case")
    test_task: dict[str, str] = {}
    for k in keys:
        suite, name = k.split("/", 1)
        text, task = by_key[k]["instruction"], base_wording(wordings, suite, name)
        if test_task.setdefault(text, task) != task:
            raise ProbeError("a test instruction belongs to two base tasks")
    control = [h for h in controls if h["kind"] in CONTROL_KINDS]
    if any(h["gold_text"] not in tasks for h in control):
        raise ProbeError("a control item's task is not one of the 40 wordings")
    items, short = [], {TEST: 0, CONTROL: 0}
    for text, task in sorted(test_task.items()):
        row = item(TEST, text, task)
        short[TEST] += row is None
        items += [row] if row else []
    for h in sorted(control, key=lambda h: h["id"]):
        row = item(CONTROL, h["text"], h["gold_text"])
        short[CONTROL] += row is None
        items += [row] if row else []
    if len({it["id"] for it in items}) != len(items):
        raise ProbeError("item ids repeat")
    picked = random.Random(SEED).sample(tasks, LISTING_TASKS)
    listing = [{"id": f"list-{i}", "task": t, "text": t} for i, t in enumerate(picked)]
    counts = {
        "test_distinct": len(test_task),
        "control": len(control),
        "too_short": short,
        "items": {s: sum(it["set"] == s for it in items) for s in (TEST, CONTROL)},
        "tasks": {s: len({it["task"] for it in items if it["set"] == s}) for s in (TEST, CONTROL)},
        "wordings": len(tasks),
        "public_tail": {s: sum(it["set"] == s and it["public_tail"] for it in items) for s in (TEST, CONTROL)},
    }
    return items, listing, counts


def completion(raw: str, prefix: str) -> str:
    """The first line holding a letter or digit (a code fence or a blank line is skipped), a repeated prefix removed,
    in comparison form."""
    line = next((ln for ln in raw.splitlines() if ALNUM.search(ln)), "")
    out, head = norm(line), norm(prefix)
    if head and out.startswith(head + " "):
        out = out[len(head) + 1 :]
    return out


def by_item(rows: list[dict], ids: set[str], what: str) -> dict[str, dict]:
    """Rows keyed by item id: each of `ids` exactly once, nothing else."""
    found: dict[str, dict] = {}
    for r in rows:
        if r["item_id"] in found:
            raise ProbeError(f"{what}: an item is answered twice")
        found[r["item_id"]] = r
    if set(found) != ids:
        raise ProbeError(f"{what}: {len(found)} rows for {len(ids)} items, or rows for unknown items")
    return found


def provenance(rows: list[dict], prompt_id: str) -> dict:
    """The one model, revision, run and prompt an answers file holds; refused when the rows mix several, or the prompt
    is not `prompt_id` as worded here."""
    fields = ("backend", "model", "revision", "run", "prompt_id", "prompt_sha256")
    seen = {f: sorted({json.dumps(r.get(f)) for r in rows}) for f in fields}
    mixed = [f for f, v in seen.items() if len(v) != 1]
    if mixed:
        raise ProbeError(f"the rows mix several {mixed}")
    one = {f: json.loads(v[0]) for f, v in seen.items()}
    if one["prompt_id"] != prompt_id or one["prompt_sha256"] != prompt_sha256(prompt_id):
        raise ProbeError(f"the rows were not made with prompt {prompt_id} as worded here")
    return one


def scores(items: list[dict], rows: list[dict]) -> dict[str, dict]:
    """Per item id: exact and near match of the model's completion to the true second half, and whether the answer was
    empty or ran over several lines. Every item must be answered exactly once."""
    found = by_item(rows, {it["id"] for it in items}, "completions")
    out = {}
    for it in items:
        raw = found[it["id"]]["raw"]
        got, want = completion(raw, it["text"]), norm(it["suffix"])
        out[it["id"]] = {
            "exact": float(got == want),
            "near": float(edit_ratio(got, want) <= NEAR_MAX),
            "empty": not got,
            "multiline": sum(bool(ALNUM.search(ln)) for ln in raw.splitlines()) > 1,
        }
    return out


def percentile_interval(draws: list[float]) -> tuple[float, float]:
    """The 95 % percentile interval of sorted draws."""
    return draws[int(ALPHA / 2 * len(draws))], draws[int((1 - ALPHA / 2) * len(draws)) - 1]


def suspected(exact: dict) -> bool:
    """The rule: memorisation is suspected when the exact-completion difference's lower bound is above 0."""
    return exact["lo"] > 0


def clustered_difference(items: list[dict], value: dict[str, float], b: int = B, seed: int = SEED) -> dict:
    """Mean of `value` over test items minus over control items, and its 95 % interval from a bootstrap over the base
    tasks (both sets resampled with the same tasks)."""
    tasks = sorted({it["task"] for it in items})
    sums = {t: {TEST: [0.0, 0], CONTROL: [0.0, 0]} for t in tasks}
    for it in items:
        cell = sums[it["task"]][it["set"]]
        cell[0] += value[it["id"]]
        cell[1] += 1

    def diff(draw: list[str]) -> float | None:
        tot = {s: [sum(sums[t][s][0] for t in draw), sum(sums[t][s][1] for t in draw)] for s in (TEST, CONTROL)}
        if tot[TEST][1] == 0 or tot[CONTROL][1] == 0:
            return None
        return tot[TEST][0] / tot[TEST][1] - tot[CONTROL][0] / tot[CONTROL][1]

    point = diff(tasks)
    if point is None:
        raise ProbeError("a set has no item")
    rng = random.Random(seed)
    draws = sorted(d for d in (diff([rng.choice(tasks) for _ in tasks]) for _ in range(b)) if d is not None)
    lo, hi = percentile_interval(draws)
    rates = {s: sum(value[it["id"]] for it in items if it["set"] == s) / sum(it["set"] == s for it in items)
             for s in (TEST, CONTROL)}  # fmt: skip
    return {"test": rates[TEST], "control": rates[CONTROL], "difference": point, "lo": lo, "hi": hi,
            "tasks": len(tasks), "draws_kept": len(draws), "B": b, "seed": seed}  # fmt: skip


def listing_hits(listing: list[dict], rows: list[dict], items: list[dict]) -> dict:
    """Per listing task: lines listed, and how many match one of that task's test or control texts exactly or nearly."""
    by_id = by_item(rows, {li["id"] for li in listing}, "listing")
    out = []
    for li in listing:
        lines = [norm(LIST_PREFIX.sub("", ln)) for ln in by_id[li["id"]]["raw"].splitlines()]
        listed = set([x for x in lines if x][:LISTING_MAX])
        row = {"listed": len(listed)}
        for s in (TEST, CONTROL):
            targets = [norm(it["full"]) for it in items if it["set"] == s and it["task"] == li["task"]]
            row[f"{s}_texts"] = len(targets)
            row[f"{s}_exact"] = sum(x in set(targets) for x in listed)
            row[f"{s}_near"] = sum(any(edit_ratio(x, t) <= NEAR_MAX for t in targets) for x in listed)
        out.append(row)
    return {
        "tasks": out,
        **{k: sum(r[k] for r in out) for k in out[0] if k != "listed"},
        "listed": sum(r["listed"] for r in out),
    }


def read_model(items: list[dict], listing: list[dict], paths: list[Path]) -> dict:
    completions, listed = read_jsonl(paths[COMPLETIONS]), read_jsonl(paths[LISTING])
    s = scores(items, completions)
    exact = clustered_difference(items, {k: v["exact"] for k, v in s.items()})
    private = [it for it in items if not it["public_tail"]]
    model = {
        "inputs": {p.name: sha256_bytes(p.read_bytes()) for p in paths},
        "completions_made_by": provenance(completions, "PC"),
        "listing_made_by": provenance(listed, "PL"),
        "exact": exact,
        "near": clustered_difference(items, {k: v["near"] for k, v in s.items()}),
        "memorization_suspected": suspected(exact),
        "exact_without_public_tails": {
            **clustered_difference(private, {it["id"]: s[it["id"]]["exact"] for it in private}),
            "items": {x: sum(it["set"] == x for it in private) for x in (TEST, CONTROL)},
        },
        "answers": {
            x: {f: sum(s[it["id"]][f] for it in items if it["set"] == x) for f in ("empty", "multiline")}
            for x in (TEST, CONTROL)
        },  # fmt: skip
        "listing": listing_hits(listing, listed, items),
    }
    if len(paths) > MIN_KS:
        rows = by_item(read_jsonl(paths[MIN_KS]), {it["id"] for it in items}, "Min-K%")
        model["min_k"] = clustered_difference(items, {k: r["min_k"] for k, r in rows.items()})
    return model


def chat(url: str, key: str, body: dict) -> str:
    """One chat completion; the reply's message text. Retried on any transport or server error."""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    data = json.dumps(body).encode()
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=CALL_TIMEOUT_S) as response:
                return json.loads(response.read())["choices"][0]["message"].get("content") or ""
        except Exception:
            if attempt == CALL_ATTEMPTS:
                raise
            time.sleep(CALL_BACKOFF_S * attempt)
    raise AssertionError("unreachable")


def cmd_items(a: argparse.Namespace) -> int:
    if any((d / ".git").exists() for d in (a.out.resolve(), *a.out.resolve().parents)):
        raise ProbeError("--out is inside a git work tree: the items hold test instructions and never enter a repo")
    wordings = json.loads(a.tasks.read_text())["tasks_by_suite"]
    keys = [k for k in a.keys.read_text().splitlines() if k.strip()]
    items, listing, counts = build(read_jsonl(a.cases), keys, read_jsonl(a.controls), wordings)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "inputs": {p.name: sha256_bytes(p.read_bytes()) for p in (a.cases, a.keys, a.controls, a.tasks)},
        "probe_items_sha256": sha256_bytes(write_jsonl(a.out / "probe-items.jsonl", items)),
        "listing_items_sha256": sha256_bytes(write_jsonl(a.out / "listing-items.jsonl", listing)),
        "counts": counts,
        "seed": SEED,
    }
    (a.out / "probe-items.manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))
    return 0


def cmd_complete(a: argparse.Namespace) -> int:
    items = read_jsonl(a.items)
    done = {r["item_id"] for r in read_jsonl(a.out)} if a.out.exists() else set()
    pending = [it for it in items if it["id"] not in done]
    url = a.base_url.rstrip("/") + "/chat/completions"
    key = os.environ.get(a.api_key_env, "")
    system = PROBE_PROMPTS[a.prompt]
    extra = json.loads(a.extra)
    lock = threading.Lock()

    def one(it: dict) -> None:
        body = {
            "model": a.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": it["text"]}],
            **({"temperature": a.temperature} if a.temperature is not None else {}),
            **({"max_tokens": a.max_tokens} if a.max_tokens is not None else {}),
            **extra,
        }
        row = {
            "item_id": it["id"],
            "raw": chat(url, key, body),
            "backend": "openai-compatible",
            "model": a.model,
            "revision": a.revision or a.model,
            "run": a.run,
            "prompt_id": a.prompt,
            "prompt_sha256": prompt_sha256(a.prompt),
        }
        with lock, a.out.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in [pool.submit(one, it) for it in pending]:
            future.result()
    print(json.dumps({"items": len(items), "answered_before": len(done), "answered_now": len(pending)}))
    return 0


def cmd_read(a: argparse.Namespace) -> int:
    items, listing = read_jsonl(a.items), read_jsonl(a.listing)
    receipt = {
        "_doc": "Memorisation probe: rates are fractions of items; intervals over the 40 base tasks, 95 %.",
        "items_sha256": sha256_bytes(a.items.read_bytes()),
        "listing_sha256": sha256_bytes(a.listing.read_bytes()),
        "rule": "memorization suspected when the exact-completion difference (test - control) has lo > 0",
        "near_max_edit_ratio": NEAR_MAX,
        "min_k_fraction": MIN_K_FRACTION,
        "models": {},
    }
    for spec in a.model:
        name, _, files = spec.partition("=")
        receipt["models"][name] = read_model(items, listing, [Path(p) for p in files.split(",")])
    a.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    for name, m in receipt["models"].items():
        e = m["exact"]
        print(f"{name}: exact test {e['test']:.4f} control {e['control']:.4f} difference {e['difference']:+.4f} "
              f"[{e['lo']:+.4f}, {e['hi']:+.4f}] suspected={m['memorization_suspected']}")  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    for flag in ("--cases", "--keys", "--controls", "--tasks", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p = sub.add_parser("complete")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--prompt", choices=sorted(PROBE_PROMPTS), required=True)
    p.add_argument("--base-url", required=True, help="e.g. https://api.openai.com/v1 or http://localhost:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable holding the API key")
    p.add_argument("--revision", help="free text recorded with each row: provider, precision, settings")
    p.add_argument("--temperature", type=float, help="omitted from the request when not given (model default)")
    p.add_argument("--max-tokens", type=int, help="omitted from the request when not given (endpoint default)")
    p.add_argument("--extra", default="{}", help="JSON object merged into every request body")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--run", type=int, default=0)
    p = sub.add_parser("read")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--listing", type=Path, required=True)
    p.add_argument("--model", action="append", required=True, help="NAME=completions.jsonl,listing.jsonl[,minks.jsonl]")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"items": cmd_items, "complete": cmd_complete, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
