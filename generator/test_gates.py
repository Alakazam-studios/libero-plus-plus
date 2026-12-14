# ABOUTME: Must-fail tests of the LIBERO-Plus-Plus gates (gates.py): a planted test case, a magnitude bin filled beyond test's
# ABOUTME: share, an out-of-range magnitude and a missing source tag are refused; test relabelled as new passes.
"""Reads LIBERO-Plus test METADATA (catalog, BDDL, scene XML), never an outcome.
Needs LIBERO_PLUS_REPO, LPP_TEST_CATALOG and the scene XMLs of LPP_POOL_DIR/xml and LPP_WORK_DIR/xml-cache (README).
Run: uv run --no-project --with numpy --with defusedxml --with rapidfuzz --with pytest python -m pytest test_gates.py"""

import copy
import json
from pathlib import Path

import gates
import paths
import pytest

REPO = paths.LIBERO_PLUS_REPO
CATALOG = paths.TEST_CATALOG
XML_ROOTS = [paths.POOL_DIR / "xml", paths.XML_CACHE]
REFERENCE = Path(__file__).resolve().parent / "gates-reference.json"
SOURCE_OF = {a: min(s) for a, s in gates.SOURCES.items()}
MOVED = 300  # camera cases pushed into the top angle bin: about 19 % of camera, far beyond the R5 bound

pytestmark = pytest.mark.skipif(
    not CATALOG.exists() or not REPO.exists() or not any(XML_ROOTS[0].rglob("*.xml")),
    reason="needs LPP_TEST_CATALOG, LIBERO_PLUS_REPO and the scene XMLs unused_pool.py fetches into LPP_POOL_DIR/xml",
)


@pytest.fixture(scope="module")
def world():
    ctx = gates.Context(REPO, XML_ROOTS)
    recs, sigs = gates.test_records(ctx, CATALOG)
    ref = json.loads(REFERENCE.read_text())
    return ctx, recs, sigs, ref


def relabelled(recs):
    """Test's own records as a 'new' set: new ids, valid sources, signatures that match nothing."""
    out, sigs = [], {}
    for i, r in enumerate(recs):
        n = {**copy.deepcopy(r), "case_id": f"new-{i}", "source": SOURCE_OF[r["axis"]]}
        out.append(n)
        sigs[n["case_id"]] = {f"fresh|{i}"}
    return out, sigs


def run(world, set_recs, set_sigs):
    _, recs, test_sigs, ref = world
    ref = {**ref, "set_size": len(set_recs)}  # the bounds at 10,000 stand in for 10,030: no recomputation
    return gates.gate(set_recs, set_sigs, test_sigs, recs, ref)


def test_control_test_relabelled_passes(world):
    fails, _ = run(world, *relabelled(world[1]))
    assert fails == []


def test_planted_test_case_is_refused(world):
    set_recs, set_sigs = relabelled(world[1])
    planted = next(iter(world[2]))
    set_sigs["new-17"] = {planted}
    fails, _ = run(world, set_recs, set_sigs)
    assert any(f.startswith("copy: 1 ") for f in fails), fails


def test_test_case_file_is_detected_as_copy_from_files_alone(world):
    ctx, _, test_sigs, _ = world
    row = next(r for r in gates.test_rows(CATALOG) if r["axis"] == "Camera Viewpoints")
    _, sigs = gates.case_record({**row, "case_id": "x", "source": "parametric"}, ctx)
    assert set(sigs) & test_sigs
    fresh = {**row, "case_id": "y", "case_name": row["case_name"].split("_view_")[0] + "_view_1_15_100_0_0_initstate_0"}
    _, fresh_sigs = gates.case_record(fresh, ctx)
    param = [s for s in fresh_sigs if s.startswith("param|")]
    assert param and not set(param) & test_sigs


def test_top_bin_overfilled_is_refused(world):
    set_recs, set_sigs = relabelled(world[1])
    top = max(r["camera_angle_deg"] for r in world[1] if r["axis"] == "camera")
    low = [r for r in set_recs if r["axis"] == "camera" and r["camera_angle_deg"] < top / 2][:MOVED]
    for r in low:
        r["camera_angle_deg"] = top
    fails, _ = run(world, set_recs, set_sigs)
    assert any(f.startswith("bin: bin:camera_angle_deg b5:") for f in fails), fails
    assert any(f.startswith("tv: bin:camera_angle_deg") for f in fails), fails


def test_out_of_range_and_missing_source_are_refused(world):
    set_recs, set_sigs = relabelled(world[1])
    cam = next(r for r in set_recs if r["axis"] == "camera")
    cam["camera_angle_deg"] = world[3]["ranges"]["camera_angle_deg"]["max"] + 1
    set_recs[0]["source"] = None
    lang = next(r for r in set_recs if r["axis"] == "language")
    lang["source"] = "parametric"
    fails, _ = run(world, set_recs, set_sigs)
    assert any(f.startswith("range:") for f in fails), fails
    assert any(f.startswith("source: 2 ") for f in fails), fails


def test_rank_subset_is_stratified_and_salted(world):
    set_recs, _ = relabelled(world[1])
    a = gates.rank_subset(set_recs, "0" * 64)
    b = gates.rank_subset(set_recs, "1" * 64)
    assert len(a) == gates.RANK_SUBSET == len(b)
    assert a == gates.rank_subset(set_recs, "0" * 64)
    assert a != b
    chosen = set(a)
    by_factor = {f: sum(1 for r in set_recs if r["axis"] == f and r["case_id"] in chosen) for f in gates.SOURCES}
    cells = {}
    for r in set_recs:
        cells.setdefault(gates.cell(r), []).append(r["case_id"])
    quota = gates.largest_remainder({k: len(v) for k, v in cells.items()}, gates.RANK_SUBSET)
    assert all(sum(c in chosen for c in ids) == quota[k] for k, ids in cells.items())
    assert abs(by_factor["camera"] - gates.RANK_SUBSET * 1599 / 10030) < len(cells) / 7  # rounding per task cell


def test_noise_copy_at_row_zero_refused_and_new_row_allowed(world):
    ctx, _, test_sigs, _ = world
    row = next(r for r in gates.test_rows(CATALOG) if r["axis"] == "Sensor Noise")
    assert row["init_row"] == 0
    _, same = gates.case_record({**row, "case_id": "x", "source": "parametric"}, ctx)
    assert set(same) & test_sigs
    _, moved = gates.case_record({**row, "case_id": "y", "source": "parametric", "init_row": 7}, ctx)
    assert not set(moved) & test_sigs


def test_every_test_case_starts_at_row_zero():
    assert {r["init_row"] for r in gates.test_rows(CATALOG)} == {0}


def quota_set(world):
    """Test's records cut to the stored cell quotas (seeded pick inside each cell): an exact-quota set of 10,000."""
    _, recs, _, ref = world
    import random

    rng = random.Random(20261107)
    by_cell = {}
    for r in recs:
        by_cell.setdefault(gates.cell(r), []).append(r)
    picked = []
    for fs, tasks in ref["cell_quota"].items():
        a, s = fs.split("|")
        for t, q in tasks.items():
            picked += rng.sample(by_cell[(a, s, t)], q)
    return relabelled(picked)


def test_exact_quota_set_passes_suite_task_factor(world):
    set_recs, set_sigs = quota_set(world)
    fails, report = gates.gate(set_recs, set_sigs, world[2], world[1], world[3])
    assert report["cells_exact"]
    assert not [f for f in fails if f.split(" ")[1] in gates.QUOTA_GATED], fails


def test_off_quota_set_is_refused_on_task(world):
    set_recs, set_sigs = quota_set(world)
    first = set_recs[0]
    other = next(
        r for r in set_recs if (r["axis"], r["suite"]) == (first["axis"], first["suite"]) and r["task"] != first["task"]
    )
    for r in [x for x in set_recs if gates.cell(x) == gates.cell(first)][:20]:
        r["task"] = other["task"]
    fails, report = gates.gate(set_recs, set_sigs, world[2], world[1], world[3])
    assert not report["cells_exact"]
    assert any(f.startswith("tv: task ") for f in fails), fails
