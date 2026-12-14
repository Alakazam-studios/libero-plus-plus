# ABOUTME: Tests of freeze.py: rows keep exactly the pinned fields + source, and each scorer constraint check refuses
# ABOUTME: what it guards (noise above 50, a robot class beyond 500, a non-integer camera, a missing base BDDL).
"""Run: uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml
--with rapidfuzz --with pulp==2.9.0 --with pytest python -m pytest test_freeze.py"""

import copy
import hashlib
import os
from pathlib import Path

import freeze
import make_hashes
import pytest

TASK = "libero_spatial/some_task"
BDDL = "(define (problem LIBERO_Tabletop_Manipulation)\n)\n"
CLASSES = {"libero_tabletop_manipulation"}
ROBOT = 360
PUBLISHED_HASH_TABLE = "8dfed229d4c04116724fb0c8d72ed6818e093280aee7bc15e87cad88c965637c"  # cases-hashes.jsonl.gz


def tree(tmp_path):
    for rel, text in ((f"bddl_files/{TASK}.bddl", BDDL), (f"init_files/{TASK}.pruned_init", "x")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    return tmp_path


def row(axis, name, robot=None):
    sha = {
        "b": hashlib.sha256(BDDL.encode()).hexdigest(),
        "i": hashlib.sha256(b"x").hexdigest(),
    }
    r = {f: None for f in freeze.FIELDS}
    r |= {
        "key": f"libero_spatial/{name}",
        "suite": "libero_spatial",
        "case_name": name,
        "task": TASK,
        "axis": axis,
        "bddl": {"relpath": f"bddl_files/{TASK}.bddl", "sha256": sha["b"]},
        "initial_state": {
            "bank_relpath": f"init_files/{TASK}.pruned_init",
            "bank_sha256": sha["i"],
            "robot_variant": f"MountedPanda{robot}" if robot else None,
            "robot_variant_index": robot or 0,
            "row": 0,
        },
        "classification": {"id": hash(name) % 10**6, "origin": "o"},
        "source": "parametric",
    }
    return r


def good():
    return [
        row("Camera Viewpoints", "some_task_view_43_0_100_0_0_initstate_0"),
        row("Robot Initial States", f"some_task_view_0_0_100_0_0_initstate_{ROBOT}", robot=ROBOT),
        row("Sensor Noise", "some_task_view_0_0_100_0_0_initstate_0_noise_50"),
    ]


def test_a_row_keeps_exactly_the_pinned_fields_and_source():
    r = good()[0] | {"seed": {"value": "ab"}, "magnitude": {}, "preflight_needed": [], "parent": None}
    scorer, prov = freeze.project(r)
    assert tuple(scorer) == freeze.FIELDS
    assert set(prov) == {"key", "draw_key", "seed", "magnitude", "preflight_needed", "parent"}
    with pytest.raises(ValueError, match="missing"):
        freeze.project({k: v for k, v in r.items() if k != "training_relation"})


def test_the_constraint_checks_pass_a_good_roster(tmp_path):
    bad, seen = freeze.checks(good(), tree(tmp_path), CLASSES)
    assert not any(bad.values()), bad
    assert seen["noise level"] == 1


@pytest.mark.parametrize(
    ("mutate", "check"),
    [
        (lambda rs: rs[2].update(case_name="some_task_view_0_0_100_0_0_initstate_0_noise_51"), "noise level outside"),
        (lambda rs: rs[0].update(case_name="some_task_view_43.5_0_100_0_0_initstate_0"), "camera whole numbers"),
        (lambda rs: rs[1]["initial_state"].update(robot_variant="MountedPanda501"), "outside MountedPanda1-500"),
        (lambda rs: rs[0]["bddl"].update(relpath="bddl_files/libero_spatial/x_view.bddl"), "not on its base BDDL"),
        (lambda rs: rs[0].update(axis="camera"), "axis not one of the seven"),
        (lambda rs: rs[0].update(extra=1), "field set differs"),
        (lambda rs: rs[0]["initial_state"].update(bank_sha256=None), "init sha null"),
    ],
)
def test_each_check_refuses_what_it_guards(tmp_path, mutate, check):
    rows = copy.deepcopy(good())
    mutate(rows)
    bad, _ = freeze.checks(rows, tree(tmp_path), CLASSES)
    hit = [k for k, v in bad.items() if v and check in k]
    assert hit, (check, bad)


def test_a_missing_base_bddl_and_an_unshipped_problem_class_are_refused(tmp_path):
    t = tree(tmp_path)
    bad, _ = freeze.checks(good(), t, set())
    assert bad["problem class not shipped"] == len(good())
    (t / f"bddl_files/{TASK}.bddl").rename(t / "moved-away.bddl")
    bad, _ = freeze.checks(good(), t, CLASSES)
    assert bad["base BDDL not beside its variants"] == len(good()) and bad["bddl missing"] == len(good())


def test_a_language_case_takes_its_virtual_name_on_its_own_bddl(tmp_path):
    name = "some_task_language_3"
    (tmp_path / "bddl_files/libero_spatial").mkdir(parents=True)
    (tmp_path / f"bddl_files/libero_spatial/{name}.bddl").write_text(BDDL)
    tree(tmp_path)
    r = row("Language Instructions", name)
    r["bddl"]["relpath"] = f"bddl_files/libero_spatial/{name}.bddl"
    scorer, prov = freeze.project(r)
    assert scorer["case_name"] == name + freeze.LANGUAGE_VIRTUAL and scorer["key"].endswith(scorer["case_name"])
    assert prov["draw_key"] == r["key"]
    bad, _ = freeze.checks([scorer], tmp_path, CLASSES)
    assert not any(bad.values()), bad
    bad, _ = freeze.checks([r], tmp_path, CLASSES)  # the draw's plain name is not a virtual name
    assert bad["virtual name not parsed (camera whole numbers)"] == 1


DRAW = Path(os.environ.get("LPP_DRAW_DIR", "lpp-work/draw-v16b")).expanduser()


@pytest.mark.skipif(not (DRAW / "cases.jsonl").exists(), reason="set LPP_DRAW_DIR to the finished draw v16b")
def test_freezing_draw_v16b_gives_the_frozen_pins_and_the_published_hash_table(tmp_path):
    summary, bad, _ = freeze.freeze(DRAW, tmp_path / "package")
    assert not any(bad.values()), bad
    assert summary["sha256"] == make_hashes.FROZEN
    data = make_hashes.gzip_bytes(make_hashes.build_rows(tmp_path / "package", make_hashes.FROZEN))
    assert hashlib.sha256(data).hexdigest() == PUBLISHED_HASH_TABLE
