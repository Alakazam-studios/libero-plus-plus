# ABOUTME: Must-fail tests of language_gates.py on synthetic text only (no test, pool or writer text is read here):
# ABOUTME: each gate passes its control and refuses a planted departure, and the leak guard refuses a planted sentence.
import collections
import json

import language_gates as lg
import numpy as np
import pytest
from scipy.stats import ks_2samp

BASES = {
    "libero_spatial/pick_bowl": "pick the black bowl next to the plate and place it on the plate",
    "libero_object/pick_milk": "pick the milk and place it in the basket",
    "libero_goal/open_drawer": "open the middle drawer of the cabinet",
    "libero_goal/bowl_stove": "put the bowl on the stove",
    "libero_10/two_pots": "put both moka pots on the stove",
}
VOCAB = lg.vocabulary(BASES)
SYN = {"pick": ["grab", "lift", "take"], "place": ["set", "put", "position"], "bowl": ["dish", "bowl"]}
SWAP_P = 0.6  # chance a word with synonyms is swapped
CONTEXT_P = 0.5  # chance a context phrase is prepended
NULL_TEST_DRAWS = 5
CONTROL_AUC_MAX = 0.7  # same generator on both sides: near chance
SHIFTED_AUC_MIN = 0.95  # padded, upper-cased writer: separated almost perfectly
CONTEXT = ["please", "could you", "when you can", "after lunch", "for the guests", "quickly now"]


def reword(rng, base):
    w = [rng.choice(SYN[x]) if x in SYN and rng.random() < SWAP_P else x for x in base.split()]
    if rng.random() < CONTEXT_P:
        w = rng.choice(CONTEXT).split() + w
    return " ".join(w)


def population(seed, per_task, transform=None):
    rng = np.random.default_rng(seed)
    rows = []
    for task, base in BASES.items():
        for _ in range(per_task):
            text = reword(rng, base)
            rows.append({"task": task, "text": transform(text) if transform else text})
    return lg.featurise(rows, BASES, VOCAB)


def padded(text):
    return "Kindly Note The Following Request Before Anything Else Happens Today " + text.upper()


def test_type_rule():
    base = "pick the alphabet soup and place it in the basket"
    assert lg.rewording_type("grab the can of letter broth and set it in the woven holder", base) == "common_sense"
    assert lg.rewording_type("the soup needs to be in the basket so pick the alphabet soup", base) == "reasoning_chain"
    long = "before lunch and after the meeting please pick the alphabet soup and place it in the basket today"
    assert lg.rewording_type(long, base) == "distraction"
    assert lg.rewording_type("take the alphabet soup and put it in the basket", base) == "paraphrase"


def test_ks_matches_scipy_and_weights():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=50), rng.normal(0.5, size=80)
    assert lg.ks(x, y, np.full(80, 1 / 80)) == pytest.approx(ks_2samp(x, y).statistic)
    # Weights that put all mass on y's values equal to x's give distance 0.
    assert lg.ks([1.0, 2.0], [1.0, 2.0, 9.0], [0.5, 0.5, 0.0]) == pytest.approx(0.0)


def test_stats_gate_control_passes_and_padding_refused():
    test = population(1, 100)
    unused = population(2, 30)
    control = [dict(r) for r in unused for _ in range(3)]  # the pool itself at three times its size: the null's centre
    v = lg.stats_gate(control, unused, test, draws=200)
    assert v["pass"] is True, v
    json.dumps(v)  # the CLI writes every verdict as JSON: numpy scalars must not reach it
    bad = population(3, 90, transform=padded)
    v = lg.stats_gate(bad, unused, test, draws=200)
    assert not v["pass"]
    assert not v["per_statistic"]["words"]["pass"]
    assert not v["per_statistic"]["oov"]["pass"]


def test_null_uses_suite_texts_for_thin_tasks():
    test = population(1, 40)
    unused = [r for r in population(2, 10) if r["task"] != "libero_goal/open_drawer"]
    comp = collections.Counter({t: 10 for t in BASES})
    null = lg.null_draws(
        unused, test, comp, draws=NULL_TEST_DRAWS
    )  # a task without unused texts falls back to its suite
    assert len(null["words"]) == NULL_TEST_DRAWS
    unused_other_suite = [r for r in unused if not r["task"].startswith("libero_goal/")]  # whole suite removed
    with pytest.raises(SystemExit):  # no text in the task nor in its suite: the draw refuses
        lg.null_draws(unused_other_suite, test, comp, draws=1)


def test_matched_test_has_the_sample_task_counts():
    test = population(1, 20)
    by_task = collections.defaultdict(list)
    for r in test:
        by_task[r["task"]].append(r)
    sample = population(2, 7)[:20]
    got = lg.matched_test(sample, by_task, np.random.default_rng(0))
    assert collections.Counter(r["task"] for r in got) == collections.Counter(r["task"] for r in sample)
    assert len({id(r) for r in got}) == len(got)  # without replacement while the task has enough cases


def test_classifier_gate_control_passes_and_style_shift_refused():
    test = population(1, 60)
    unused = population(2, 15)
    base = {"n": len(unused), **lg.baseline_summary(lg.classifier_aucs(unused, test, len(unused), repeats=8))}
    assert base["median"] < CONTROL_AUC_MAX
    good = population(4, 40)
    v = lg.classifier_gate(good, test, base)
    assert v["pass"] is True
    json.dumps(v)
    bad = population(5, 40, transform=padded)
    v = lg.classifier_gate(bad, test, base)
    assert not v["pass"]
    assert v["writer_auc_median"] > SHIFTED_AUC_MIN


def cells_for(rate_by_type, n=100):
    return {f"{t}|{task}": {"n": n, "k": round(n * r)} for t, r in rate_by_type.items() for task in BASES}


def sample_rows(model, rate_by_type, per_type=75, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t, r in rate_by_type.items():
        tasks = list(BASES)
        k = round(per_type * r)
        succ = [True] * k + [False] * (per_type - k)
        rng.shuffle(succ)
        rows += [{"model": model, "type": t, "task": tasks[i % len(tasks)], "success": s} for i, s in enumerate(succ)]
    return rows


def test_behaviour_gate_bounds():
    rates = dict.fromkeys(lg.TYPES, 0.8)
    ref = {m: cells_for(rates) for m in lg.BEHAVIOUR_MODELS}
    same = [r for m in lg.BEHAVIOUR_MODELS for r in sample_rows(m, rates)]
    v = lg.behaviour_gate(same, ref)
    json.dumps(v)
    assert v["pass"] is True and not any(t["flag"] for m in v["models"].values() for t in m["types"].values())
    easier = dict.fromkeys(lg.TYPES, 0.88)  # 8 pt easier on every type: refused on the overall bound
    v = lg.behaviour_gate([r for m in lg.BEHAVIOUR_MODELS for r in sample_rows(m, easier)], ref)
    assert not v["pass"]
    one_off = {**rates, "common_sense": 0.5}  # one type far off: flagged; overall 7.5 pt off: refused too
    v = lg.behaviour_gate([r for m in lg.BEHAVIOUR_MODELS for r in sample_rows(m, one_off)], ref)
    assert v["models"]["pi05-base"]["types"]["common_sense"]["flag"]
    assert not v["models"]["pi05-base"]["types"]["paraphrase"]["flag"]


def test_wilson_interval():
    lo, hi = lg.wilson(80, 100)
    assert lo == pytest.approx(0.7112, abs=1e-3) and hi == pytest.approx(0.8666, abs=1e-3)


def test_leak_guard_refuses_a_planted_sentence():
    texts = ["Pick up the black bowl next to the cookie box and place it on the plate"]
    lg.assert_no_text({"words": [1, 2, 3]}, texts)
    with pytest.raises(SystemExit):
        lg.assert_no_text({"note": "pick up the black bowl next to the cookie box and place it on the plate"}, texts)


def test_blind_read_items_hide_the_source():
    writer = population(1, 20)
    unused = population(2, 20)
    shown, key = lg.blind_items(writer, unused)
    per = lg.BLIND_PER_SOURCE
    assert len(shown) == 2 * per and collections.Counter(key.values()) == {"writer": per, "unused": per}
    assert all(set(x) == {"item", "text"} for x in shown)
    again, key2 = lg.blind_items(writer, unused)
    assert json.dumps(again) == json.dumps(shown) and key2 == key
