# ABOUTME: Tests of finalize.py: a pick takes the failed slot's classification id and its lowest-ranked pass, the id
# ABOUTME: guard refuses a moved or repeated id, and draw v16 rebuilds byte for byte from its inputs.
"""Run: uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml
--with rapidfuzz --with pulp==2.9.0 --with pytest python -m pytest test_finalize.py"""

import hashlib
import json

import finalize
import paths
import pytest

S = paths.WORK_DIR  # draw-v15b, cand-r1, kcand, preflight-v1: the draw v16 inputs (not distributed)
PF = paths.WORK_DIR / "pf15"  # the second layout preflight's failures and banked init states
V16_CASES = "dd8268c34fe1af9b9a935ed5604a409d09705886c1355d2b4bd69eade981a565"
V16_MANIFEST = "44d9a09bb6edfd38ec191618e895e0ec62a2f1f137d0d89cf35160e757f172ae"
V16_ROWS = 9999  # 10,000 less the one slot no round-1 candidate filled
B_ID = 11  # the classification id of failed case "b" in the synthetic roster


def row(key, cid):
    return {"key": key, "classification": {"id": cid, "origin": "o"}, "source": "extended", "magnitude": {}}


def test_a_pick_takes_the_failed_slots_id_and_its_lowest_ranked_pass():
    prev = [row("a", 10), row("b", B_ID), row("c", 12)]
    cands = {"b1": row("b1", 0), "b2": row("b2", 1), "c1": row("c1", 2)}
    meta = {"b1": {"replaces": "b", "rank": 1}, "b2": {"replaces": "b", "rank": 2}, "c1": {"replaces": "c", "rank": 1}}
    rows, unfilled, stats = finalize.pick(prev, {"b", "c"}, {"b2"}, cands, meta)
    assert [r["key"] for r in rows] == ["a", "b2"] and unfilled == ["c"] and stats["rank 2"] == 1
    assert rows[1]["classification"]["id"] == B_ID
    finalize.check_ids(prev, rows, unfilled)
    rows, _, _ = finalize.pick(prev, {"b", "c"}, {"b1", "b2", "c1"}, cands, meta)
    assert [r["key"] for r in rows] == ["a", "b1", "c1"]
    with pytest.raises(ValueError, match="not candidates"):
        finalize.pick(prev, {"b"}, {"zz"}, cands, meta)


def test_the_id_guard_refuses_a_candidate_id_or_a_repeat():
    prev = [row("a", 10), row("b", 11)]
    with pytest.raises(ValueError, match="moved"):
        finalize.check_ids(prev, [row("a", 10), row("b1", 0)], [])  # a candidate's own row number leaked
    with pytest.raises(ValueError, match="kept places"):
        finalize.check_ids(prev, [row("a", 10)], [])
    dup = [row("a", 10), row("a2", 10)]
    with pytest.raises(ValueError, match="duplicate"):
        finalize.check_ids(dup, dup, [])


@pytest.mark.skipif(
    not (S / "cand-r1/cases.jsonl").exists() or not (PF / "failures.txt").exists(),
    reason="draw v16 inputs not in LPP_WORK_DIR",
)
def test_draw_v16_rebuilds_byte_for_byte(tmp_path):
    out = tmp_path / "draw-v16"
    summary = finalize.finalize(
        S / "draw-v15b",
        [S / "cand-r1"],
        PF / "failures.txt",
        [S / "kcand/pass-r1.txt"],
        out,
        [S / "preflight-v1", PF / "bank", PF / "k5/merged"],
    )
    assert summary["sha256"]["cases.jsonl"] == V16_CASES
    assert hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest() == V16_MANIFEST
    assert summary["stats"]["preflight still needed"] == 0 and summary["stats"]["unfilled slots"] == 1
    rows = [json.loads(x) for x in (out / "cases.jsonl").read_text().splitlines()]
    assert len(rows) == V16_ROWS
    with pytest.raises(FileExistsError):
        finalize.finalize(S / "draw-v15b", [S / "cand-r1"], PF / "failures.txt", [], out, [])
