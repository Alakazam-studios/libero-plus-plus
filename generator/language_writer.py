# ABOUTME: Writer and validity judge of the LIBERO-Plus-Plus language cases (rules R3/R4): DeepSeek V4 Pro through
# ABOUTME: OpenRouter, fixed settings, raw requests and responses cached under $LPP_WORK_DIR/writer, spend metered and capped.
"""Run with OPENROUTER_API_KEY in the environment (read from the environment only, never from argv):

    uv run --no-project --python 3.12 python language_writer.py write --slots S.jsonl --out C.jsonl
    ... judge --items I.jsonl --out J.jsonl        (same objects, goal and target as the base task; nothing else)

A request is cached by the sha256 of its body: a rerun with the same body reads the cached response and spends nothing.
The prompt holds only the base task's LIBERO instruction, the rewording type and the target magnitude bin.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

import paths

SCRATCH = paths.WRITER_DIR
RAW = SCRATCH / "raw"
SPEND = SCRATCH / "spend.jsonl"
URL = "https://openrouter.ai/api/v1/chat/completions"
SPEND_CAP_USD = 10.0
WORKERS = 6
TRIES = 4
SERVER_ERROR = (
    500  # an OpenRouter error at or above this code (502 empty response, 504 provider timeout): retried, then skipped
)
BAD_BODY = 502  # the code given to a reply whose body does not parse, so that it retries as a 5xx

SETTINGS = {
    "model": "deepseek/deepseek-v4-pro-0813",
    "provider": {"order": ["DeepSeek"], "allow_fallbacks": False},
    "temperature": 0,
    "reasoning": {"enabled": False},
    "usage": {"include": True},
    "max_tokens": 1500,
}

# The gate's four types (language_gates.rewording_type), in plain words consistent with its rule; the LIBERO-Plus
# paper's three (arXiv 2510.13626, A.6) plus paraphrase.
TYPES = {
    "common_sense": (
        "Common Sense: refer to the objects indirectly, by commonsense descriptions of what they are or what they are "
        "used for, so that most of the original's content words are gone."
    ),
    "reasoning_chain": (
        "Reasoning Chain: state the task as a step or a short chain of reasons (for example what needs to be done and "
        "why), so the action follows from it."
    ),
    "distraction": (
        "Distraction: add context that is irrelevant to the task, making the instruction about one and a half times "
        "as long as the original or longer."
    ),
    "paraphrase": (
        "Paraphrase: ask for the same task in other words; a short polite or situational lead-in is fine, but no new "
        "step and no reason, and the text stays under one and a half times the original's length."
    ),
}

WRITE_SYSTEM = """You rewrite instructions for a robot manipulation benchmark.
Rewrite the original instruction with the rewording type below. Every rewrite must ask the robot for exactly the same
task: the same objects, the same action, the same target place or state. Add no step and drop none.

Rewording type. {type_definition}

Examples of this type, written by the benchmark's authors for other tasks (original, then rewrite):
{examples}

Write like the authors' rewrites above: a person typing a quick request to a household robot, with the plain verbs
and phrasing they use. Do not copy an example. How the authors phrase this type: {style}.
Surface form, as in the examples:
- no punctuation at all: no period, comma, apostrophe, hyphen, colon, semicolon, question mark, exclamation mark or
  quotation mark;
- contractions without the apostrophe (Its, Dont, Lets) and hyphenated words written as one word (darkcolored);
- {case_rule};
- never write the word akita.

Target size of the change, measured against the original after lower-casing and removing punctuation:
- character edit distance divided by the length of the longer text: between {edit_lo:.2f} and {edit_hi:.2f};
- word Jaccard distance (1 minus shared distinct words over all distinct words): between {jac_lo:.2f} and {jac_hi:.2f}.

Return JSON only: {{"instructions": [{n} different rewrites]}}. Plain English, no numbering."""
WRITE_USER = "Original instruction: {instruction}"

JUDGE_SYSTEM = """You check rewrites of robot task instructions.
The rewrite must ask the robot for the same task as the original: the same objects to manipulate, the same goal action,
the same target place or state, with no step added or missing. Extra context that does not change the task is allowed.
A commonsense description in place of an object name is allowed when it clearly picks out the same object.
Return JSON only: {"same_objects": true or false, "same_goal": true or false, "same_target": true or false}."""
JUDGE_USER = "Original: {instruction}\nRewrite: {candidate}"

# How the authors phrase each type, read from the clean pool (draw v14, template v5): the pool's common phrasings, after
# a writer-versus-pool text classifier still found template v4's wording separable (AUC 0.81).
STYLE = {
    "common_sense": (
        "they grasp, lift, retrieve or pick up the object and deposit, set or place it, and describe each object by "
        "what it is or what it is used for (often used for, typically used for, designed for); a bowl, plate or pan "
        "is usually a dish or a container and a basket, box or tray a container, as in darkcolored dish or woven "
        "container; they rarely say set or put"
    ),
    "reasoning_chain": (
        "most start by stating where the object should end up and why, then ask for the action, often politely; "
        "vary the wording from one text to the next and do not join the parts with so"
    ),
    "distraction": (
        "they open with a short remark about the scene, the time or the person, different every time, and the "
        "request that follows is usually pick up the object and place it, often with please; the opening and the "
        "request are two separate clauses, never linked by so; do not start with since or I think"
    ),
    "paraphrase": (
        "most open with a short lead-in or a polite request rather than a bare verb, as in for the table setting, as "
        "part of cleanup, in the kitchen, could you, would you, lets, or the bowl needs relocating, and then ask to "
        "pick up the object and place it; vary the openings"
    ),
}

# How a rewrite starts, per request: the clean pool's share of texts starting lower-case, per type (measured on the
# 247 clean rewordings: common_sense 0.60, paraphrase 0.06, distraction 0.01, reasoning_chain 0.00).
CASE_RULES = {"upper": "start with a capital letter", "lower": "start with a lower-case letter"}
LOWER_SHARE = {"common_sense": 0.60, "paraphrase": 0.06, "distraction": 0.01, "reasoning_chain": 0.0}

# Earlier templates: v1 (one canary call: the paper's three types, no examples), v2 (examples added;
# never called), v3 (draws v10-v13: the gate's four types in plain words, examples labelled by the gate's rule).
# v4 (draw v14 candidate batch only): the authors' surface form (no punctuation, case per CASE_RULES and LOWER_SHARE),
# after language gate 3 failed on v13 (writer text separable from test by style).
# v5 (draw v14 candidate batch only): v4 plus the authors' phrasing per type (STYLE) and 5 examples per request.
# v6 (draw v14 candidate batch only): v5 with STYLE re-read from the pool's openings per type and a paraphrase
# definition that allows a short lead-in (the pool's paraphrases are 17 words on average, v5's 11).
# v7 (draw v14 candidate batch only): v6 with the pool's object words for common_sense (dish, container) and the
# distraction request as pick up and place in its own clause (v6 linked them by so in 27 % of distractions, the
# pool in 1 %);
# language.N_EXAMPLES 8 (was 5).
# v8 (this file, draw v14): v7 without the quoted openers for distraction and reasoning_chain (v7 repeated
# them: start, meal, has to), and language.N_EXAMPLES 12.
# v9 (candidate batch only, rejected; template 61542401...): v8 with the authors' way of joining two parts (a capital
# letter or two spaces where the punctuation was). Classifier AUC 0.717 against v8's 0.671: the mid-text capitals (Put, Pick)
# became the tell, so v8 was kept.
TEMPLATE_SHA256_V1 = "03c04eb83177c8208dbcf6bb47a19abefedb40dc71e326e427e2cfe8417fc540"
TEMPLATE_SHA256_V2 = "021ca79a49f2e5ab1fd4e06e872d55799bf210fe5e664e9c7ada8cd350f7011a"
TEMPLATE_SHA256_V3 = "bd0f61769258d8d8fc1f75d7569b24feb0b10cdc65b64ff54490d2222d002bc6"
TEMPLATE_SHA256_V4 = "d82e609ccb9291791baea444abd827baddc3a0f5faeab576bd024d238b3fca8e"
TEMPLATE_SHA256_V5 = "5a1381e60f8c49cc07a236414913ae4a23d25be0937732e02da479495ec0bca0"
TEMPLATE_SHA256_V6 = "49bf561f3c7a73236cd455e42d7c992bdedce94d8d49bd4912339d45f61dec09"
TEMPLATE_SHA256_V7 = "1dc155ad80eda1300694234ec12a2d4503b41af16615ce2a9f9a142fac7d4456"

TEMPLATE_SHA256 = hashlib.sha256(
    json.dumps(
        [WRITE_SYSTEM, WRITE_USER, JUDGE_SYSTEM, JUDGE_USER, TYPES, CASE_RULES, LOWER_SHARE, STYLE], sort_keys=True
    ).encode()
).hexdigest()

_lock = threading.Lock()


def spent():
    if not SPEND.exists():
        return 0.0
    return sum(json.loads(line)["usd"] for line in SPEND.read_text().splitlines() if line.strip())


class ProviderFailed(Exception):
    """The pinned provider failed on every try (an OpenRouter 5xx error: empty response, timeout)."""


def server_error(out):
    """The code of an OpenRouter 5xx error body, or None."""
    code = int((out.get("error") or {}).get("code") or 0)
    return code if code >= SERVER_ERROR else None


def call(system, user):
    """One chat call with the fixed settings; cached by body hash; refuses once the meter reaches the cap."""
    body = {**SETTINGS, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    data = json.dumps(body, sort_keys=True).encode()
    key = hashlib.sha256(data).hexdigest()
    path = RAW / f"{key}.json"
    if path.exists():
        return key, json.loads(path.read_text())["response"]
    with _lock:
        if spent() >= SPEND_CAP_USD:
            raise SystemExit(f"spend cap reached: {spent():.4f} USD")
    req = urllib.request.Request(
        URL,
        data=data,
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
    )
    out = None
    for i in range(TRIES):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            try:
                out = json.loads(raw)
            except json.JSONDecodeError:
                # A 200 whose body is only keep-alive whitespace (seen once, writer round 7): the stream was cut, so the
                # call is retried like a 5xx. Its cost, if any, is not in the body and so not on the meter.
                out = {"error": {"code": BAD_BODY, "message": f"unparseable body of {len(raw)} bytes"}}
            if server_error(out) is None:
                break
        except urllib.error.HTTPError as e:
            if e.code < SERVER_ERROR:
                raise
            out = {"error": {"code": e.code, "message": str(e)}}
        except (urllib.error.URLError, TimeoutError):
            if i == TRIES - 1:
                raise
        time.sleep(2 * (i + 1))
    assert out is not None
    if server_error(out) is not None:
        raise ProviderFailed(key)
    if out.get("provider") != "DeepSeek":
        raise SystemExit(f"provider {out.get('provider')!r} served the call; settings pin DeepSeek: {out.get('error')}")
    usd = float(out.get("usage", {}).get("cost", 0.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"request": body, "response": out}) + "\n")
    with _lock, SPEND.open("a") as f:
        f.write(json.dumps({"key": key, "usd": usd, "model": out.get("model"), "provider": out.get("provider")}) + "\n")
    return key, out


def content_json(resp):
    text = resp["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def case_of(slot):
    """The request's case rule: lower with the pool's share for its type, by a hash of the request (no rng state)."""
    key = json.dumps({k: slot[k] for k in ("task", "type", "edit_bin", "jaccard_bin", "n", "purpose")}, sort_keys=True)
    u = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 16**8
    return "lower" if u < LOWER_SHARE[slot["type"]] else "upper"


def write_one(slot):
    system = WRITE_SYSTEM.format(
        case_rule=CASE_RULES[case_of(slot)],
        style=STYLE[slot["type"]],
        type_definition=TYPES[slot["type"]],
        edit_lo=slot["edit"][0],
        edit_hi=slot["edit"][1],
        jac_lo=slot["jaccard"][0],
        jac_hi=slot["jaccard"][1],
        n=slot["n"],
        examples="\n".join(f"- {e['original']} -> {e['text']}" for e in slot["examples"]),
    )
    try:
        key, resp = call(system, WRITE_USER.format(instruction=slot["instruction"]))
    except ProviderFailed as e:  # no outputs from this request; its slot stays open for the next round
        print(f"skipped: provider failed on every try, call {e}", file=sys.stderr)
        return []
    texts = [t.strip() for t in content_json(resp).get("instructions", []) if isinstance(t, str) and t.strip()]
    if resp["choices"][0].get("finish_reason") == "length":  # the reply hit max_tokens: its JSON is cut
        print(f"cut at max_tokens: call {key}, {len(texts)} texts kept", file=sys.stderr)
    return [
        {
            **slot,
            "text": t,
            "call": key,
            "model": resp.get("model"),
            "provider": resp.get("provider"),
            "template": TEMPLATE_SHA256,
        }
        for t in texts
    ]


def judge_one(item):
    try:
        key, resp = call(JUDGE_SYSTEM, JUDGE_USER.format(instruction=item["instruction"], candidate=item["text"]))
    except ProviderFailed as e:  # no verdict: the text stays "awaiting the judge" and is never used
        print(f"skipped: provider failed on every try, call {e}", file=sys.stderr)
        return []
    v = content_json(resp)
    ok = all(v.get(k) is True for k in ("same_objects", "same_goal", "same_target"))
    return {**item, "valid": ok, "verdict": v, "judge_call": key}


def run(fn, items, out):
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(fn, items))
    flat = [x for r in results for x in (r if isinstance(r, list) else [r])]
    out.write_text("".join(json.dumps(x) + "\n" for x in flat))
    print(
        json.dumps({"items": len(items), "out": len(flat), "spent_usd": round(spent(), 4), "template": TEMPLATE_SHA256})
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("write", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--slots" if name == "write" else "--items", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    sub.add_parser("template")
    args = ap.parse_args()
    if args.cmd == "template":
        print(TEMPLATE_SHA256)
        return
    src = args.slots if args.cmd == "write" else args.items
    items = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    run({"write": write_one, "judge": judge_one}[args.cmd], items, args.out)


if __name__ == "__main__":
    main()
