# ABOUTME: The exclusion rule on constructed poses (9.9 deg excludes, 10.0 keeps, circular yaw, same task only, scale
# ABOUTME: ignored), the paper-figure guard, and an end-to-end run whose outputs build_mix's loader accepts.
import hashlib
import json

import numpy as np
import pytest
from pairs import exclusion as ex

NOMINAL = (0.0, 0.0, 100.0, 0.0, 0.0)


def mask(frames, tasks, cases):
    return ex.excluded(np.array(frames, float), np.array(tasks), cases).tolist()


def test_a_case_9_9_deg_away_excludes_the_frame():
    assert mask([(9.9, 0, 100, 0, 0)], [0], {0: {(0, 0, 100, 0, 0)}}) == [True]


@pytest.mark.parametrize("field", [0, 1, 3, 4])
def test_each_angle_field_counts(field):
    frame = list(NOMINAL)
    frame[field] = 9.9
    assert mask([frame], [0], {0: {(0, 0, 100, 0, 0)}}) == [True]


def test_exactly_10_deg_is_kept_and_scale_is_not_compared():
    assert mask([(10.0, 0, 100, 0, 0), (0, 0, 140, 0, 0)], [0, 0], {0: {(0, 0, 100, 0, 0)}}) == [False, True]


def test_yaw_is_circular():
    assert mask([(-0.5, 0, 100, 0, 0), (-1.5, 0, 100, 0, 0)], [0, 0], {0: {(9, 0, 100, 0, 0)}}) == [True, False]


def test_only_the_same_task_counts():
    assert mask([(0, 0, 100, 0, 0)], [1], {0: {(0, 0, 100, 0, 0)}}) == [False]


def test_the_paper_guard_passes_the_paper_figures():
    ex.check_expected(53.8, np.full(ex.EXPECTED_PAIRS, 10.0), ex.EXPECTED_EPISODES)


@pytest.mark.parametrize(
    "kept, angles, episodes",
    [
        (53.95, np.full(1599, 10.0), 1600),
        (53.8, np.r_[np.full(1598, 12.0), 9.99], 1600),
        (53.8, np.full(1598, 12.0), 1600),
        (53.8, np.full(1599, 12.0), 1599),
    ],
)
def test_the_paper_guard_refuses(kept, angles, episodes):
    with pytest.raises(ex.Refusal):
        ex.check_expected(kept, angles, episodes)


def test_a_run_writes_what_build_mix_checks(tmp_path):
    dtype = [("index", "i8"), ("episode", "U64"), ("pose", "f8", (5,))]
    rows = [
        (0, "libero_goal/open_the_drawer:demo_1", (5.0, 0, 100, 0, 0)),
        (1, "libero_goal/open_the_drawer:demo_1", (40.0, 0, 100, 0, 0)),
        (2, "libero_goal/open_the_drawer:demo_2", (0.0, 0, 150, 0, 0)),
        (3, "libero_goal/push_the_plate:demo_1", (2.0, 0, 100, 0, 0)),
    ]
    tags = tmp_path / "frame_tags.npy"
    np.save(tags, np.array(rows, dtype=dtype), allow_pickle=False)
    cases = {"libero_goal": [
        {"name": "open_the_drawer_view_0_0_100_0_0_initstate_0", "category": "Camera Viewpoints"},
        {"name": "push_the_plate_view_0_0_100_0_0_initstate_0", "category": "Lighting"},
    ]}
    raw = json.dumps(cases).encode()
    r = ex.run(tags, raw, tmp_path / "out", check_paper=False)
    assert np.load(tmp_path / "out" / "exclusion.npy").tolist() == [0, 2]
    ready = json.loads((tmp_path / "out" / "READY.json").read_text())
    sha = hashlib.sha256((tmp_path / "out" / "exclusion.npy").read_bytes()).hexdigest()
    assert ready["exclusion_npy_sha256"] == sha == r["files"]["exclusion.npy"]["sha256"]
    assert ready["receipt_sha256"] == hashlib.sha256((tmp_path / "out" / "receipt.json").read_bytes()).hexdigest()
    assert r["inputs"]["frame_tags"]["sha256"] == hashlib.sha256(tags.read_bytes()).hexdigest()
    assert (r["bank"]["frames"], r["excluded_frames"], r["kept_frames"], ready["count"]) == (4, 2, 2, 2)
