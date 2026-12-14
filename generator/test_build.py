# ABOUTME: Tests of the LIBERO-Plus-Plus builder (build.py): seeds reproduce and move with the attempt, parametric draws land in
# ABOUTME: their bins and ranges, extended BDDLs parse and stay clear, and the blind gate refuses a skewed set.
"""Blind like the builder: reads gates-reference.json, the authors' repo and the unused files only; no catalog.
Needs LIBERO_PLUS_REPO and LPP_POOL_DIR/unused_stems.txt (README); scene XMLs are fetched into LPP_WORK_DIR/xml-cache.
Run: uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml --with rapidfuzz
     --with pulp==2.9.0 --with pytest python -m pytest test_build.py"""

import collections
import copy
import json
import math

import build
import gates
import language_writer
import numpy as np
import paths
import pytest

BUMPED = 7  # an attempt number given to one slot, as a copy refusal does
TYPES = ["bag_of_yeast", "can_of_sardines", "canned_food__1"]
CLEARANCE_M = 0.01
SHIFT_M = (0.30, 0.33)  # a displacement bin inside test's range (m)
TOP_ANGLE = 70.0  # deg, inside test's top angle bin
ABOVE_RANGE = 90.0  # deg, above test's largest camera angle
MOVED = 300  # camera cases pushed to the top bin: ~19 % of camera, far beyond the R5 bound
pytestmark = pytest.mark.skipif(not build.REPO.exists() or not build.UNUSED_STEMS.exists(), reason="repo not here")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    out = tmp_path_factory.mktemp("draw") / "draw"
    out.mkdir()
    w = build.World(out)
    w.xml_dir = paths.XML_CACHE  # reuse the fetched authors' XMLs across runs
    w.ctx.xml_roots = [w.xml_dir, build.POOL_XML]
    return w, out


def test_seed_is_reproducible_and_moves_with_attempt():
    assert build.seed_of("camera|x|0", 1) == build.seed_of("camera|x|0", 1)
    assert build.seed_of("camera|x|0", 1) != build.seed_of("camera|x|0", 2)


def test_parametric_quotas_bins_and_ranges(world):
    w, _ = world
    rows = build.camera_cases(w, 1, {}) + build.robot_cases(w, 1, {}) + build.noise_cases(w, 1, {})
    recs = []
    for row in rows:
        gate_row = {
            "case_id": f"{row['suite']}/{row['case_name']}",
            "axis": build.FACTOR_AXIS[row["factor"]],
            "suite": row["suite"],
            "task": row["task"],
            "case_name": row["case_name"],
            "bddl": row["bddl_rel"],
            "source": "parametric",
        }
        rec, _ = gates.case_record(gate_row, w.ctx, bddl_root=build.LIB)
        recs.append(rec)
    cells = build.cell_check(w, recs)
    for f in ("camera", "robot", "noise"):
        assert all(v["diff"] == 0 for k, v in cells.items() if k.startswith(f + "|")), f
    for r in recs:
        for mag in gates.MAGNITUDES.get(r["axis"], ()):
            rng = w.ref["ranges"][mag]
            assert rng["min"] - 1e-9 <= r[mag] <= rng["max"] + 1e-9
    robot = collections.Counter(
        gates.bin_of(r["robot_offset_rad"], w.specs["robot_offset_rad"]) for r in recs if r["axis"] == "robot"
    )
    want = collections.Counter()
    for s in gates.SUITES:
        want.update(w.quota("bin:robot_offset_rad", s))
    assert robot == want
    assert len({r["case_id"] for r in recs}) == len(recs)
    noise_rows = [r for r in rows if r["factor"] == "noise"]
    assert all(r["row"] in build.NOISE_ROWS for r in noise_rows)
    assert all(r["row"] == 0 for r in rows if r["factor"] != "noise")
    views = [r["draw"]["view"] for r in rows if r["factor"] == "camera"]
    assert all(all(isinstance(v, int) for v in view) for view in views)


def test_attempt_changes_the_draw(world):
    w, _ = world
    a = [r["case_name"] for r in build.robot_cases(w, 1, {})]
    b = [r["case_name"] for r in build.robot_cases(w, 2, {})]
    assert a != b
    slot = build.robot_cases(w, 1, {})[0]["slot"]
    c = build.robot_cases(w, 1, {slot: BUMPED})
    assert c[0]["slot"] == slot and c[0]["attempt"] == BUMPED
    assert c[0]["seed"] != build.robot_cases(w, 1, {})[0]["seed"]


def test_extended_files_parse_and_stay_clear(world):
    w, out = world
    parse = build.load_parser()
    r = np.random.default_rng(0)
    task = next(t for t in w.tasks if len(build.authors_add_points(w, t)) >= build.MIN_ADD_POINTS)
    text, why = build.distractor_file(w, task, f"bddl_files/{task}.bddl", len(TYPES), TYPES, r, CLEARANCE_M)
    assert why is None
    p = out / "bddl_files" / f"{task}_add_9999.bddl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    assert build.validity({}, p, parse) == []
    rec = build.file_record(w, "layout", task, p)
    assert rec["layout_kind"] == "distractor" and rec["layout_added"] == len(TYPES)
    text, why = build.displacement_file(w, task, SHIFT_M[0], SHIFT_M[1], r)
    assert why is None
    p2 = out / "bddl_files" / f"{task}_level9_sample9999.bddl"
    p2.write_text(text)
    assert build.validity({}, p2, parse) == []
    rec = build.file_record(w, "layout", task, p2)
    assert (
        rec["layout_kind"] == "displacement" and 100 * SHIFT_M[0] <= rec["layout_magnitude"] <= 100 * SHIFT_M[1] + 1e-4
    )


def test_blind_gate_refuses_a_skewed_set(world):
    w, _ = world
    rows = build.camera_cases(w, 1, {})
    recs = []
    for row in rows:
        gate_row = {
            "case_id": f"{row['suite']}/{row['case_name']}",
            "axis": "Camera Viewpoints",
            "suite": row["suite"],
            "task": row["task"],
            "case_name": row["case_name"],
            "bddl": row["bddl_rel"],
            "source": "parametric",
        }
        recs.append(gates.case_record(gate_row, w.ctx, bddl_root=build.LIB)[0])
    fails, _ = build.blind_gate(w, recs)
    assert not [f for f in fails if "camera" in f], fails
    skewed = copy.deepcopy(recs)
    for r in skewed[:MOVED]:
        r["camera_angle_deg"], r["camera_distance_frac"], r["camera_family"] = TOP_ANGLE, 0.0, "orbit"
    fails, _ = build.blind_gate(w, skewed)
    assert any("camera_angle_deg" in f for f in fails)
    bad = copy.deepcopy(recs)
    bad[0]["source"] = "pool"
    bad[1]["camera_angle_deg"] = ABOVE_RANGE
    fails, _ = build.blind_gate(w, bad)
    assert any(f.startswith("source") for f in fails) and any(f.startswith("range") for f in fails)


def test_a_refused_slot_moves_alone(world):
    w, _ = world
    first = build.camera_cases(w, 1, {}) + build.robot_cases(w, 1, {})
    bump = {first[0]["slot"]: 2, first[-1]["slot"]: 3}
    again = build.camera_cases(w, 1, bump) + build.robot_cases(w, 1, bump)
    moved = [(a["slot"], a["case_name"] != b["case_name"]) for a, b in zip(first, again, strict=True)]
    assert {s for s, changed in moved if changed} == set(bump)
    names = [r["case_name"] for r in again]
    assert len(names) == len(set(names))


def test_language_pairs_complete_both_bin_marginals(world):
    w, _ = world
    suite = "libero_goal"
    ew = collections.Counter(w.quota("bin:language_edit", suite))
    jw = collections.Counter(w.quota("bin:language_jaccard_dist", suite))
    pairs = build.lang.coupled_pairs(ew, jw, build.rng_of("t", 1))
    assert collections.Counter(e for e, _ in pairs) == ew
    assert collections.Counter(j for _, j in pairs) == jw


def test_writer_file_sets_only_the_instruction_and_near_examples_are_refused(world):
    w, out = world
    task = sorted(w.cells[("language", "libero_goal")])[0]
    text = "Kindly see to it that the task gets done as written"
    rel = build.lang.writer_file(w, out, task, text, build.EXT_INDEX)
    new, base = (out / rel).read_text(), (build.LIB / "bddl_files" / f"{task}.bddl").read_text()
    assert f"(:language {text})" in new
    assert build.lang.LANG_RE.sub("", new) == build.lang.LANG_RE.sub("", base)
    assert w.ctx.bddl(out / rel)["language"] == text
    example = [{"stem": "s", "original": "o", "text": text + "!"}]
    assert build.lang.writer_text_ok(w, task, text, example) == "near-copy of a prompt example"
    assert build.lang.writer_text_ok(w, task, w.base[task]["language"], []) == "equals the base instruction"
    assert build.lang.writer_text_ok(w, task, "a (b)", []) == "format"
    assert build.lang.writer_text_ok(w, task, "put it in; close it", []) == "format"
    assert build.lang.writer_text_ok(w, task, text, []) is None


def test_server_error_codes():
    """Only an OpenRouter 5xx error body is retried and then skipped; anything else stops or passes."""
    empty, timeout = 502, 504
    assert language_writer.server_error({"error": {"code": empty, "message": "empty"}}) == empty
    assert language_writer.server_error({"error": {"code": str(timeout)}}) == timeout
    assert language_writer.server_error({"error": {"code": 429}}) is None
    assert language_writer.server_error({"provider": "DeepSeek"}) is None


def test_a_redraw_without_bar_texts_keeps_the_previous_roster(tmp_path):
    """Draw v14's first set build kept nothing: the keep lines sat under --bar-texts. A redraw given only the
    previous roster and its refusals keeps every case not refused, and the language cell counts."""
    lang_axis, light_axis = build.FACTOR_AXIS["language"], build.FACTOR_AXIS["light"]

    def row(i, axis, source, ltype=None):
        task = "libero_goal/put_the_bowl_on_the_plate"
        return {
            "key": f"{task}_{i}",
            "task": task,
            "axis": axis,
            "source": source,
            "classification": {"id": i},
            "bddl": {"relpath": f"bddl_files/{task}_{i}.bddl"},
            "instruction": {"bddl": f"text {i}"},
            "magnitude": {"language_type": ltype} if ltype else {},
        }

    rows = [
        row(1, light_axis, "extended"),
        row(2, lang_axis, "pool", "paraphrase"),
        row(3, lang_axis, "writer", "paraphrase"),
    ]
    roster = tmp_path / "cases.jsonl"
    roster.write_text("".join(json.dumps(r) + "\n" for r in rows))
    refused = tmp_path / "refused.json"
    refused.write_text(json.dumps({"refused": [{"case_id": rows[2]["key"]}]}))
    excl, keep, prev_dir, cells, prev = build.redraw_inputs(build.load_exclusions(None), roster, refused, None)
    assert [r["key"] for r in keep["light"]] == [rows[0]["key"]]
    assert [r["key"] for r in keep["language"]] == [rows[1]["key"]]
    assert cells == collections.Counter({(rows[0]["task"], "paraphrase"): 2})
    assert prev_dir == tmp_path and len(prev) == len(rows)
    assert excl["texts"] == [(rows[2]["task"], "text 3")]


ADDED = 2  # distractors added on top of the failing case's parent
STOVE_TASK = "libero_goal/open_the_top_drawer_and_put_the_bowl_inside"
SMOKE3_STOVE = "libero_goal/open_the_top_drawer_and_put_the_bowl_inside_moved_level9_sample9027.bddl"  # draw v13


def test_a_distractor_adds_each_category_once_and_never_the_ink_cartridge(world):
    """First layout preflight: 26 build failures (KeyError '<type>_1') came from adding a category the scene already had,
    declared on a second line; boxed_ink_cartridge drops 0.2525 m on every case and seed (an asset offset)."""
    w, _ = world
    task = "libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
    parent = f"bddl_files/{task}_add_18.bddl"  # the parent of a failing case: holds can_of_sardines_1 already
    present = {t for _, t in build.up.parse_bddl(build.LIB / parent)["objects"]}
    assert "can_of_sardines" in present
    asked = ["can_of_sardines", "boxed_ink_cartridge", *[t for t in TYPES if t != "can_of_sardines"], "ketchup"]
    text, why = build.distractor_file(w, task, parent, ADDED, asked, np.random.default_rng(0), CLEARANCE_M)
    assert why is None
    objs = build.up.sexpr_block(text, ":objects")
    lines = [ln.split(" - ")[1].strip() for ln in objs.splitlines() if " - " in ln]
    assert len(lines) == len(set(lines)), "a category declared on two lines"
    added = [t for t in lines if t not in present]
    assert len(added) == ADDED and "boxed_ink_cartridge" not in added
    assert all(f"{t}_1 - {t}" in objs for t in added)
    _, why = build.distractor_file(
        w, task, parent, ADDED, ["can_of_sardines", "boxed_ink_cartridge"], np.random.default_rng(0), CLEARANCE_M
    )
    assert why == "too few categories absent from the scene"


def test_a_moved_fixture_never_sits_under_another_object(world):
    """Preflight smoke 3 (draw v13): a stove moved 44.6 cm sat under the plate's edge, which the region-box check let
    through. With LPP_WORK_DIR/draw-v13 present, that file is checked too."""
    w, _ = world
    base = (build.LIB / "bddl_files" / f"{STOVE_TASK}.bddl").read_text()
    ws = build.workspace_of(base)

    def depths(text):
        regs = build.regions_of(text)
        return build.footprint_depths(text, ws, {n: v for n, (t, v) in regs.items() if t == ws})

    before = depths(base)
    smoke = paths.WORK_DIR / "draw-v13" / SMOKE3_STOVE
    if smoke.exists():
        after = depths(smoke.read_text())
        assert after[("stove_region", "plate_region")] > max(0.0, before[("stove_region", "plate_region")])
    r = np.random.default_rng(0)
    for _ in range(5):
        text, why = build.displacement_file(w, STOVE_TASK, SHIFT_M[0], SHIFT_M[1], r)
        assert why is None
        assert all(d <= max(0.0, before[k]) for k, d in depths(text).items())


def test_fixture_radius_reads_the_offset_collision_box():
    """The stove's collision box (half sides 0.095 m) sits 0.15 m off its body origin; its far corner is the radius."""
    assert build.fixture_radius("flat_stove") == pytest.approx(math.hypot(0.15 + 0.095, 0.095), abs=1e-3)


def test_layout_inits_take_only_pass_cases_whose_file_matches_the_manifest(tmp_path):
    """The preflight's PASS cases keep its banked init file; a FAIL case gets none; a changed local copy refuses."""
    ok, bad = "init_files/libero_newobj/s/a_add_9001.pruned_init", "init_files/libero_newobj/s/b_add_9002.pruned_init"
    (tmp_path / ok).parent.mkdir(parents=True)
    (tmp_path / ok).write_bytes(b"state")
    sha = build.sha256_file(tmp_path / ok)
    (tmp_path / "manifest.json").write_text(json.dumps({ok: sha}))
    rows = [
        {"verdict": "PASS", "init_relpath": ok, "init_sha256": sha},
        {"verdict": "FAIL", "init_relpath": bad, "init_sha256": None},
    ]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert build.layout_inits(tmp_path) == {ok: (sha, tmp_path / ok)}
    (tmp_path / ok).write_bytes(b"changed")
    with pytest.raises(AssertionError, match="differs from the manifest"):
        build.layout_inits(tmp_path)


def test_relax_cells_cap_each_cell_and_leave_the_others_inside_their_bins(tmp_path):
    import language

    path = tmp_path / "relax.json"
    path.write_text(json.dumps([["s/a", "paraphrase", 1], ["s/b", "common_sense", None]]))
    budget = language.OutsideBudget(build.relax_cells(path))
    assert budget.allows("s/a", "paraphrase")
    budget.spend("s/a", "paraphrase")
    assert not budget.allows("s/a", "paraphrase")  # the cell's one outside case is used
    with pytest.raises(AssertionError):
        budget.spend("s/a", "paraphrase")
    for _ in range(5):
        budget.spend("s/b", "common_sense")  # no cap
    assert not budget.allows("s/a", "reasoning_chain")  # same task, another type: not relaxed
    assert not budget.allows("s/c", "paraphrase")
    assert language.OutsideBudget(True).allows("s/c", "paraphrase")
    assert not language.OutsideBudget(False).allows("s/c", "paraphrase")


def test_an_ink_cartridge_variant_is_excluded_and_a_gapped_distractor_keeps_its_gap(world):
    """Layout preflight v15: boxed_ink_cartridge__3 failed 78 of 87 cases on the same drop; added objects nearer than
    0.12 m to another object moved in 36 % of cases."""
    w, _ = world
    assert build.excluded_type("boxed_ink_cartridge__3") and build.excluded_type("boxed_ink_cartridge")
    assert not build.excluded_type("box_of_yogurt__1")
    task = "libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
    asked = ["boxed_ink_cartridge__3", *TYPES]
    gap = build.GAP_LADDER[-1]
    text, why = build.distractor_file(
        w, task, f"bddl_files/{task}.bddl", len(TYPES), asked, np.random.default_rng(0), 0.0, gap=gap
    )
    assert why is None and "boxed_ink_cartridge" not in text
    regs = build.regions_of(text)
    ws = build.workspace_of(text)
    added = [v for n, (t, v) in regs.items() if n.startswith("add_object_region") and t == ws]
    others = [v for n, (t, v) in regs.items() if t == ws]
    assert len(added) == len(TYPES)
    assert all(build.box_gap(a, b) >= gap for a in added for b in others if b is not a)


def test_a_reach_guarded_displacement_keeps_every_moved_corner_in_reach(world):
    """Layout preflight v15: no grasp point beyond 0.80 m (xy) of the robot base passed; 67 cases failed on reach."""
    w, _ = world
    task = "libero_goal/put_the_cream_cheese_in_the_bowl"
    base = (build.LIB / "bddl_files" / f"{task}.bddl").read_text()
    bxy = build.ROBOT_BASE_XY[build.workspace_of(base)]
    breg = build.regions_of(base)
    r = np.random.default_rng(0)
    for _ in range(5):
        text, why = build.displacement_file(w, task, SHIFT_M[0], SHIFT_M[1], r, gap=build.GAP_LADDER[-1], reach=True)
        assert why is None
        regs = build.regions_of(text)
        for n, (_, b) in regs.items():
            if b != breg[n][1]:
                assert build.corner_reach(b, bxy) <= max(build.REACH_XY, build.corner_reach(breg[n][1], bxy)) + 1e-9
