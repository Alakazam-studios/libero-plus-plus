# ABOUTME: Language gates of LIBERO-Plus-Plus: text statistics, a two-sample classifier and the behaviour bounds,
# ABOUTME: each judged against the authors' unused rewordings as the null (README, "Language gates").
"""Every bound here was fixed before any writer output was read. Read-only on text files.

Run with: uv run --no-project --with numpy --with defusedxml --with rapidfuzz --with scikit-learn python
language_gates.py <cmd> ...

  reference --repo R --catalog C --pool-jsonl P --receipts NAME=PATH ... --out language-gates-reference.json
      Test's aggregates (statistic quantiles, type mix, per-type behaviour rates), the null distances at the planned
      writer composition and the classifier baseline (unused vs test). No test text leaves: the json is checked
      against every test instruction before it is written.
  check --writer W.jsonl --reference REF --repo R --catalog C --pool-jsonl P [--out verdict.json]
      Gates 2 and 3 on the writer cases that would enter the set. Exit 0 PASS, 1 REFUSED.
  behaviour --sample S.jsonl --reference REF --repo R [--out verdict.json]
      Gate 4 on the scored sacrificial sample. Exit 0 PASS, 1 REFUSED (per-type flags never refuse alone).
  blind-read --writer W.jsonl --repo R --pool-jsonl P --out-items I.jsonl --out-key K.json
      Check 5: 50 writer + 50 unused, shuffled with the fixed seed, source hidden; the key goes to a separate file.

A writer row (JSONL): task ("<suite>/<base task stem>"), text (the instruction exactly as the case BDDL's (:language)
will hold it). A sample row adds model (a key of BEHAVIOUR_MODELS) and success (bool).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates
import unused_pool as up

# ---------- pre-registered constants (fixed before any writer output was read; never loosened) ----------

STATS = ("words", "edit", "oov")  # numeric statistics, compared by the two-sample Kolmogorov-Smirnov distance
TYPE_STAT = "type"  # categorical, compared by total variation distance
TYPES = ("common_sense", "reasoning_chain", "distraction", "paraphrase")
NULL_DRAWS = 1000
NULL_SEED = 20261108
NULL_PERCENTILE = 95
THIN_TASK = 3  # a task with fewer clean unused texts than this draws its null cases from its suite's clean texts

# Type rule: the authors publish no type per file (task_classification.json has id, name, category, level only).
KEPT_MAX = 0.5  # share of the base instruction's content words kept, below which the objects were redescribed
DISTRACTION_RATIO = 1.5  # word count over the base's, at or above which context was added
FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "it",
        "its",
        "this",
        "that",
        "them",
        "they",
        "on",
        "in",
        "into",
        "onto",
        "of",
        "to",
        "at",
        "from",
        "with",
        "by",
        "for",
        "both",
        "up",
        "down",
        "pick",
        "place",
        "put",
        "turn",
        "open",
        "close",
        "push",
        "set",
        "then",
        "next",
        "between",
        "top",
        "front",
        "right",
        "left",
        "bottom",
        "middle",
        "center",
        "back",
        "under",
        "over",
        "inside",
    ]
)
REASONING_MARKERS = (
    "needs to",
    "need to",
    "has to",
    "have to",
    "should be",
    "should end up",
    "must be",
    "calls for",
    "belongs",
    "so that",
    "in order to",
    "make sure",
    "ensure",
    "requires",
    "the goal",
    "your goal",
    "the task is",
    "we want",
    "i want",
    "ready for",
    "because",
    "since",
    "therefore",
)

# Classifier (gate 3).
CLF_REPEATS = 200
CLF_FOLDS = 5
CLF_SEED = 20261108
CLF_NGRAMS = (2, 4)  # character n-grams inside word boundaries, raw case (the policy sees the case)
CLF_MIN_DF = 2
CLF_C = 1.0
CLF_MAX_ITER = 2000

# Behaviour (gate 4).
SAMPLE_SIZE = 300
OVERALL_PT = 5.0
WILSON_Z = 1.959963984540054
# name -> (weights sha256 first 8, what was scored, sha256 of its per-case test outcomes: JSONL suite, name, success)
BEHAVIOUR_MODELS = {
    "pi05-base": (
        "8a240bac",
        "base pi0.5, one pass on the LIBERO-Plus test set",
        "8b4259e476f59aae02031254e66f9b5fb5d64cdfe4c9df3763d467384adeca0c",
    ),
    "mx-lg": (
        "b535f56a",
        "pi0.5 fine-tuned on LIBERO-Plus demonstrations then a language stage, one pass on the LIBERO-Plus test set",
        "3be5732a6c8c666a5cdabf6fcec3ee11e99eb7af91ba57bb3ca8b833019aba73",
    ),
}

BLIND_PER_SOURCE = 50
BLIND_SEED = 20261109

LANG_AXIS = "Language Instructions"
N_BASE_TASKS = 40
PERTURBED = re.compile(r"_(language|light|table|tb|add)_\d+$|_level\d+_sample\d+$")  # the authors' variant suffixes


# ---------- text features ----------


def words(text):
    return up.norm_text(text).split()


def rewording_type(text, base_text):
    """Fixed rule, in order: common_sense when fewer than KEPT_MAX of the base's content words survive; reasoning_chain
    when a reasoning marker phrase occurs; distraction when the text has DISTRACTION_RATIO times the base's words or
    more; paraphrase otherwise."""
    w, w0 = words(text), words(base_text)
    content = {x for x in w0 if x not in FUNCTION_WORDS}
    kept = len(content & set(w)) / len(content) if content else 1.0
    if kept < KEPT_MAX:
        return "common_sense"
    padded = f" {' '.join(w)} "
    if any(f" {m} " in padded for m in REASONING_MARKERS):
        return "reasoning_chain"
    if len(w) >= DISTRACTION_RATIO * len(w0):
        return "distraction"
    return "paraphrase"


def features(text, base_text, vocab):
    w = words(text)
    edit = gates.language_magnitude(text, base_text)["language_edit"]
    return {
        "words": float(len(w)),
        "edit": edit,
        "oov": sum(x not in vocab for x in w) / len(w) if w else 0.0,
        "type": rewording_type(text, base_text),
    }


# ---------- loading ----------


def base_texts(repo):
    root = Path(repo) / "libero/libero/bddl_files"
    out = {}
    for suite in gates.SUITES:
        for p in sorted((root / suite).glob("*.bddl")):
            if not PERTURBED.search(p.stem) and " copy" not in p.stem:
                out[f"{suite}/{p.stem}"] = up.parse_bddl(p)["language"]
    return out


def vocabulary(bases):
    return {w for t in bases.values() for w in words(t)}


def bddl_language(path):
    return up.parse_bddl(Path(path))["language"]


def test_rows(repo, catalog):
    """Test's language cases: (case key, suite, case name, task, text). Reads test text: the gate only, never the builder."""
    root = Path(repo) / "libero/libero"
    rows = []
    for line in Path(catalog).read_text().splitlines():
        r = json.loads(line)
        if r["axis"] == LANG_AXIS:
            rows.append(
                {
                    "key": r["key"],
                    "suite": r["suite"],
                    "case_name": r["case_name"],
                    "task": r["task"],
                    "text": bddl_language(root / r["bddl"]["relpath"]),
                }
            )
    return rows


def unused_rows(repo, pool_jsonl):
    """The clean unused rewordings: unused, not an editor copy, clear of every training file and of test (R3 strict)."""
    root = Path(repo) / "libero/libero/bddl_files"
    rows = []
    for line in Path(pool_jsonl).read_text().splitlines():
        r = json.loads(line)
        if r["factor"] != "language" or r["used"] or r["copy_file"] or not gates.language_clean(r["feat"])[1]:
            continue
        rows.append({"task": f"{r['suite']}/{r['base']}", "text": bddl_language(root / r["suite"] / r["file"])})
    return rows


def featurise(rows, bases, vocab):
    for r in rows:
        if r["task"] not in bases:
            raise SystemExit(f"refused: task {r['task']} is not one of the 40 base tasks")
        r.update(features(r["text"], bases[r["task"]], vocab))
    return rows


# ---------- distances ----------


def ks(x, y, wy):
    """Two-sample Kolmogorov-Smirnov distance between x (equal weights) and y with weights wy (summing to 1)."""
    x, y, wy = np.asarray(x, float), np.asarray(y, float), np.asarray(wy, float)
    grid = np.union1d(x, y)
    xs = np.sort(x)
    fx = np.searchsorted(xs, grid, side="right") / len(x)
    order = np.argsort(y, kind="stable")
    cw = np.concatenate([[0.0], np.cumsum(wy[order])])
    fy = cw[np.searchsorted(y[order], grid, side="right")]
    return float(np.max(np.abs(fx - fy)))


def tv(p, q):
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def test_weights(test, comp):
    """Weight of each test case so that test's task mix equals the sample's composition `comp` (task -> count)."""
    per_task = collections.Counter(r["task"] for r in test)
    missing = [t for t in comp if per_task[t] == 0]
    if missing:
        raise SystemExit(f"refused: tasks with no test language case: {missing[:3]}")
    n = sum(comp.values())
    return np.array([comp.get(r["task"], 0) / n / per_task[r["task"]] for r in test])


def distances(sample, test, comp):
    w = test_weights(test, comp)
    out = {s: ks([r[s] for r in sample], [r[s] for r in test], w) for s in STATS}
    p = collections.Counter(r["type"] for r in sample)
    q = collections.defaultdict(float)
    for r, wi in zip(test, w, strict=True):
        q[r["type"]] += wi
    out[TYPE_STAT] = tv({k: v / len(sample) for k, v in p.items()}, dict(q))
    return out


def null_draws(unused, test, comp, draws=NULL_DRAWS, seed=NULL_SEED):
    """Distances(test, a sample of the clean unused pool at composition `comp`), `draws` times. Per task, comp[task]
    cases drawn with replacement from that task's clean unused texts, or from its suite's when the task has fewer than
    THIN_TASK of them."""
    by_task = collections.defaultdict(list)
    by_suite = collections.defaultdict(list)
    for i, r in enumerate(unused):
        by_task[r["task"]].append(i)
        by_suite[r["task"].split("/")[0]].append(i)
    sources = {t: by_task[t] if len(by_task[t]) >= THIN_TASK else by_suite[t.split("/")[0]] for t in comp}
    empty = [t for t, s in sources.items() if not s]
    if empty:
        raise SystemExit(f"refused: no clean unused text in the task nor its suite: {empty[:3]}")
    rng = np.random.default_rng(seed)
    out = {s: [] for s in (*STATS, TYPE_STAT)}
    for _ in range(draws):
        idx = np.concatenate([rng.choice(sources[t], size=comp[t], replace=True) for t in sorted(comp)])
        d = distances([unused[i] for i in idx], test, comp)
        for s, v in d.items():
            out[s].append(v)
    return {s: np.array(v) for s, v in out.items()}


def stats_gate(writer, unused, test, draws=NULL_DRAWS, seed=NULL_SEED):
    comp = collections.Counter(r["task"] for r in writer)
    null = null_draws(unused, test, comp, draws, seed)
    obs = distances(writer, test, comp)
    rows = {}
    for s in (*STATS, TYPE_STAT):
        bound = float(np.percentile(null[s], NULL_PERCENTILE))
        rows[s] = {
            "writer_vs_test": round(obs[s], 6),
            "null_median": round(float(np.median(null[s])), 6),
            "bound_p95": round(bound, 6),
            "pass": bool(obs[s] <= bound),
        }
    return {"n_writer": len(writer), "pass": all(r["pass"] for r in rows.values()), "per_statistic": rows}


# ---------- two-sample classifier ----------


def numeric(rows):
    return np.array([[r[s] for s in STATS] + [r["type"] == t for t in TYPES] for r in rows], float)


def cv_auc(neg, pos, seed):
    """Out-of-fold AUC of a fixed logistic regression separating `pos` (label 1) from `neg` (label 0)."""
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    rows = list(neg) + list(pos)
    y = np.array([0] * len(neg) + [1] * len(pos))
    texts = [r["text"] for r in rows]
    num = numeric(rows)
    prob = np.zeros(len(rows))
    for tr, te in StratifiedKFold(CLF_FOLDS, shuffle=True, random_state=seed).split(texts, y):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=CLF_NGRAMS, min_df=CLF_MIN_DF, lowercase=False)
        sc = StandardScaler()
        xtr = sparse.hstack([vec.fit_transform([texts[i] for i in tr]), sc.fit_transform(num[tr])]).tocsr()
        xte = sparse.hstack([vec.transform([texts[i] for i in te]), sc.transform(num[te])]).tocsr()
        clf = LogisticRegression(C=CLF_C, max_iter=CLF_MAX_ITER, solver="liblinear", random_state=seed)
        prob[te] = clf.fit(xtr, y[tr]).predict_proba(xte)[:, 1]
    return float(roc_auc_score(y, prob))


def matched_test(sample, test_by_task, rng):
    """Test cases with the same per-task counts as `sample`, drawn without replacement inside each task."""
    out = []
    for t, c in sorted(collections.Counter(r["task"] for r in sample).items()):
        pool = test_by_task[t]
        if not pool:
            raise SystemExit(f"refused: task {t} has no test language case")
        idx = rng.choice(len(pool), size=min(c, len(pool)), replace=False)
        if c > len(pool):
            idx = np.concatenate([idx, rng.choice(len(pool), size=c - len(pool), replace=True)])
        out += [pool[i] for i in idx]
    return out


def classifier_aucs(other, test, n, repeats=CLF_REPEATS, seed=CLF_SEED):
    """Per repeat r: n cases of `other` (all of it when it has n), n task-matched test cases, the CV AUC."""
    test_by_task = collections.defaultdict(list)
    for r in test:
        test_by_task[r["task"]].append(r)
    aucs = []
    for k in range(repeats):
        rng = np.random.default_rng([seed, k])
        o = other if len(other) == n else [other[i] for i in rng.choice(len(other), size=n, replace=False)]
        aucs.append(cv_auc(matched_test(o, test_by_task, rng), o, seed + k))
    return np.array(aucs)


def baseline_summary(aucs):
    p50, p95 = float(np.median(aucs)), float(np.percentile(aucs, NULL_PERCENTILE))
    return {"median": round(p50, 6), "p95": round(p95, 6), "margin": round(p95 - p50, 6), "repeats": len(aucs)}


def classifier_gate(writer, test, baseline):
    aucs = classifier_aucs(writer, test, baseline["n"], baseline["repeats"])
    med = float(np.median(aucs))
    limit = baseline["median"] + baseline["margin"]
    return {
        "n_per_side": baseline["n"],
        "writer_auc_median": round(med, 6),
        "writer_auc_p05_p95": [round(float(np.percentile(aucs, 5)), 6), round(float(np.percentile(aucs, 95)), 6)],
        "baseline_auc_median": baseline["median"],
        "margin": baseline["margin"],
        "limit": round(limit, 6),
        "pass": bool(med <= limit),
    }


# ---------- behaviour (gate 4) ----------


def wilson(k, n, z=WILSON_Z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(mid - half), float(mid + half))


def receipts(path, sha):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"refused: {path} sha256 differs from the pinned {sha[:8]}")
    out = {}
    for line in data.decode().splitlines():
        r = json.loads(line)
        if r.get("error"):
            raise SystemExit(f"refused: {path} has an errored case")
        out[(r["suite"], r["name"])] = bool(r["success"])
    return out


def test_rates(test, outcome):
    """Aggregates only: per (type, task) the language cases and successes of one model's test pass."""
    cells = collections.defaultdict(lambda: [0, 0])
    for r in test:
        k = (r["suite"], r["case_name"])
        if k not in outcome:
            raise SystemExit("refused: a test language case has no outcome in the receipts")
        c = cells[f"{r['type']}|{r['task']}"]
        c[0] += 1
        c[1] += outcome[k]
    return {k: {"n": v[0], "k": v[1]} for k, v in sorted(cells.items())}


def expected_rate(cells, sample_rows, type_filter=None):
    """Test's rate weighted to the sample's (type, task) counts; a cell test lacks falls back to the task's rate over
    all types, then to the type's rate over all tasks."""
    by_task = collections.defaultdict(lambda: [0, 0])
    by_type = collections.defaultdict(lambda: [0, 0])
    for key, v in cells.items():
        ty, task = key.split("|", 1)
        by_task[task][0] += v["n"]
        by_task[task][1] += v["k"]
        by_type[ty][0] += v["n"]
        by_type[ty][1] += v["k"]
    total = 0.0
    rows = [r for r in sample_rows if type_filter is None or r["type"] == type_filter]
    for r in rows:
        c = cells.get(f"{r['type']}|{r['task']}") if type_filter else None
        if c is None and type_filter is None:
            c = {"n": by_task[r["task"]][0], "k": by_task[r["task"]][1]}
        if c is None or c["n"] == 0:
            c = {"n": by_type[r["type"]][0], "k": by_type[r["type"]][1]}
        total += c["k"] / c["n"]
    return total / len(rows)


def behaviour_gate(sample, ref_rates):
    out = {"models": {}, "pass": True}
    for model in BEHAVIOUR_MODELS:
        rows = [r for r in sample if r["model"] == model]
        if not rows:
            raise SystemExit(f"refused: no sample rows for {model}")
        cells = ref_rates[model]
        obs = 100 * sum(r["success"] for r in rows) / len(rows)
        exp = 100 * expected_rate(cells, rows)
        m = {
            "n": len(rows),
            "sample_pct": round(obs, 2),
            "test_pct_at_sample_mix": round(exp, 2),
            "gap_pt": round(obs - exp, 2),
            "pass": bool(abs(obs - exp) <= OVERALL_PT),
            "types": {},
        }
        for t in TYPES:
            tr = [r for r in rows if r["type"] == t]
            if not tr:
                continue
            k = sum(r["success"] for r in tr)
            lo, hi = wilson(k, len(tr))
            e = expected_rate(cells, tr, type_filter=t)
            m["types"][t] = {
                "n": len(tr),
                "sample_pct": round(100 * k / len(tr), 2),
                "wilson95_pct": [round(100 * lo, 2), round(100 * hi, 2)],
                "test_pct": round(100 * e, 2),
                "flag": not (lo <= e <= hi),
            }
        out["models"][model] = m
        out["pass"] = out["pass"] and m["pass"]
    return out


# ---------- leak guard ----------


def assert_no_text(payload, texts, min_words=4):
    """Refuses when any test instruction (normalised, at least `min_words` words), or its raw form, appears in the
    serialised payload."""
    blob = json.dumps(payload)
    low = up.norm_text(blob)
    for t in texts:
        n = up.norm_text(t)
        if t in blob or (len(n.split()) >= min_words and n in low):
            raise SystemExit("refused: a test instruction appears in the output")


# ---------- commands ----------


def quantiles(vals):
    return [round(float(q), 6) for q in np.percentile(vals, [5, 25, 50, 75, 95])]


def planned_composition(test, unused):
    """The writer composition the build would have with the strict clean pool used first: per task, test's language
    quota at 1,533 cases (largest remainder) minus the clean unused texts of that task (at most the quota)."""
    per_task = collections.Counter(r["task"] for r in test)
    quota = gates.largest_remainder(per_task, round(len(test) * gates.SET_SIZE / 10_030))
    pool = collections.Counter(r["task"] for r in unused)
    return collections.Counter({t: q - min(q, pool[t]) for t, q in quota.items() if q - min(q, pool[t]) > 0})


def load_all(args):
    bases = base_texts(args.repo)
    if len(bases) != N_BASE_TASKS:
        raise SystemExit(f"refused: {len(bases)} base tasks found, expected {N_BASE_TASKS}")
    vocab = vocabulary(bases)
    test = featurise(test_rows(args.repo, args.catalog), bases, vocab)
    unused = featurise(unused_rows(args.repo, args.pool_jsonl), bases, vocab)
    return bases, vocab, test, unused


def cmd_reference(args):
    _, vocab, test, unused = load_all(args)
    comp = planned_composition(test, unused)
    null = null_draws(unused, test, comp)
    base_aucs = classifier_aucs(unused, test, len(unused))
    rates = {}
    for spec in args.receipts:
        name, path = spec.split("=", 1)
        _, _, sha = BEHAVIOUR_MODELS[name]
        cells = test_rates(test, receipts(path, sha))
        n, k = sum(v["n"] for v in cells.values()), sum(v["k"] for v in cells.values())
        rates[name] = {"overall_pct": round(100 * k / n, 3), "n": n, "cells": cells}
    ref = {
        "what": "language gates reference: test aggregates, null distances, classifier baseline",
        "constants": {
            "null_draws": NULL_DRAWS,
            "null_seed": NULL_SEED,
            "null_percentile": NULL_PERCENTILE,
            "thin_task": THIN_TASK,
            "clf": [CLF_REPEATS, CLF_FOLDS, CLF_SEED, list(CLF_NGRAMS), CLF_MIN_DF, CLF_C],
            "sample_size": SAMPLE_SIZE,
            "overall_pt": OVERALL_PT,
        },
        "n_test": len(test),
        "n_unused_clean": len(unused),
        "base_vocabulary_words": len(vocab),
        "test": {
            **{s: quantiles([r[s] for r in test]) for s in STATS},
            "type_shares": {t: round(sum(r["type"] == t for r in test) / len(test), 4) for t in TYPES},
        },
        "unused": {
            **{s: quantiles([r[s] for r in unused]) for s in STATS},
            "type_shares": {t: round(sum(r["type"] == t for r in unused) / len(unused), 4) for t in TYPES},
        },
        "quantiles_are": "p5, p25, p50, p75, p95",
        "null_at_planned_composition": {
            "n": sum(comp.values()),
            "tasks": len(comp),
            "per_statistic": {
                s: {
                    "median": round(float(np.median(v)), 6),
                    "p95_bound": round(float(np.percentile(v, NULL_PERCENTILE)), 6),
                }
                for s, v in null.items()
            },
            "note": "illustration; `check` recomputes the null at the writer set's own task composition",
        },
        "classifier_baseline": {"n": len(unused), **baseline_summary(base_aucs)},
        "behaviour_test_rates": rates,
    }
    assert_no_text(ref, [r["text"] for r in test])
    Path(args.out).write_text(json.dumps(ref, indent=1, sort_keys=False) + "\n")
    print(json.dumps({k: ref[k] for k in ("n_test", "n_unused_clean", "classifier_baseline")}))
    print(json.dumps(ref["null_at_planned_composition"]["per_statistic"]))


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def cmd_check(args):
    ref = json.loads(Path(args.reference).read_text())
    bases, vocab, test, unused = load_all(args)
    writer = featurise(read_jsonl(args.writer), bases, vocab)
    verdict = {
        "stats_gate": stats_gate(writer, unused, test),
        "classifier_gate": classifier_gate(writer, test, ref["classifier_baseline"]),
    }
    verdict["pass"] = verdict["stats_gate"]["pass"] and verdict["classifier_gate"]["pass"]
    assert_no_text(verdict, [r["text"] for r in test])
    text = json.dumps(verdict, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if verdict["pass"] else 1


def cmd_behaviour(args):
    ref = json.loads(Path(args.reference).read_text())
    bases = base_texts(args.repo)
    vocab = vocabulary(bases)
    sample = featurise(read_jsonl(args.sample), bases, vocab)
    rates = {m: v["cells"] for m, v in ref["behaviour_test_rates"].items()}
    verdict = behaviour_gate(sample, rates)
    text = json.dumps(verdict, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if verdict["pass"] else 1


def blind_items(writer, unused, seed=BLIND_SEED, per_source=BLIND_PER_SOURCE):
    rng = np.random.default_rng(seed)
    w = [writer[i] for i in rng.choice(len(writer), size=per_source, replace=False)]
    u = [unused[i] for i in rng.choice(len(unused), size=per_source, replace=False)]
    items = [("writer", r) for r in w] + [("unused", r) for r in u]
    order = rng.permutation(len(items))
    shown, key = [], {}
    for pos, i in enumerate(order, 1):
        src, r = items[i]
        shown.append({"item": pos, "text": r["text"]})
        key[str(pos)] = src
    return shown, key


def cmd_blind(args):
    writer = read_jsonl(args.writer)
    unused = unused_rows(args.repo, args.pool_jsonl)
    shown, key = blind_items(writer, unused)
    Path(args.out_items).write_text("".join(json.dumps(x) + "\n" for x in shown))
    Path(args.out_key).write_text(json.dumps({"seed": BLIND_SEED, "key": key}, indent=1) + "\n")
    print(f"wrote {args.out_items} ({len(shown)} items) and {args.out_key}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "check", "behaviour", "blind-read"):
        p = sub.add_parser(name)
        p.add_argument("--repo", type=Path, required=True)
        if name in ("reference", "check"):
            p.add_argument("--catalog", type=Path, required=True)
        if name != "behaviour":
            p.add_argument("--pool-jsonl", type=Path, required=True)
        if name == "reference":
            p.add_argument("--receipts", action="append", default=[], help="NAME=PATH, NAME a BEHAVIOUR_MODELS key")
            p.add_argument("--out", type=Path, required=True)
        if name == "check":
            p.add_argument("--writer", type=Path, required=True)
            p.add_argument("--reference", type=Path, required=True)
            p.add_argument("--out", type=Path)
        if name == "behaviour":
            p.add_argument("--sample", type=Path, required=True)
            p.add_argument("--reference", type=Path, required=True)
            p.add_argument("--out", type=Path)
        if name == "blind-read":
            p.add_argument("--writer", type=Path, required=True)
            p.add_argument("--out-items", type=Path, required=True)
            p.add_argument("--out-key", type=Path, required=True)
    args = ap.parse_args(argv)
    fn = {"reference": cmd_reference, "check": cmd_check, "behaviour": cmd_behaviour, "blind-read": cmd_blind}
    return fn[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
