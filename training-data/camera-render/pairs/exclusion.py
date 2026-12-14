# ABOUTME: The stage-2 test-camera exclusion: bank frames whose camera pose is within 10 deg (angle fields only) of a
# ABOUTME: same-task LIBERO-Plus camera test case, as sorted bank-local int64 indices + receipt, the input build_mix reads.
"""python3 -m pairs.exclusion --frame-tags <bank>/meta/frame_tags.npy [--cases <task_classification.json>]
    [--fork <LIBERO-plus checkout>] --out <dir> [--check-paper-figures]

Rule: a bank frame is EXCLUDED if a camera-axis test case of the same task has a pose within R = 10 deg of it, where
the distance is the max over the four angle fields' differences (yaw H, roll R and elevation E circular, pitch V
plain), strict <. Scale S is not compared, so every distance-only draw (H = V = R = E = 0) is excluded. Cases are the
"Camera Viewpoints" rows of the fork's task_classification.json (cameras/spec.py parses them the same way); their pose
is their name's `_view_H_V_S_R_E_` field.

--frame-tags: one row per bank frame, in bank index order, with fields `index` (0..N-1), `episode` ("<suite>/<task>:
demo_k", as pairs/split.episode_key writes it) and `pose` (the frame's drawn [H, V, S, R, E], signed angles).

Writes <out>/exclusion.npy, <out>/receipt.json and <out>/READY.json. --check-paper-figures refuses unless the run
reproduces the paper's bank: 53.8 % of frames kept (within 0.1 pt), all 1,599 (task, pose) case pairs >= 10 deg from
their nearest kept same-task frame, and all 1,600 episodes keeping a frame. On the paper's bank: 125,079 of 270,685
frames excluded, 145,606 kept (53.792 %)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from cameras import spec

R_DEG = 10.0
ANGLE_FIELDS = (0, 1, 3, 4)
PITCH_FIELD = 1
FULL_TURN = 360
RULE = "same-task test camera within 10 deg"
EXPECTED_KEPT_PCT, KEPT_TOL_PT = 53.8, 0.1
EXPECTED_PAIRS = 1599
EXPECTED_EPISODES = 1600
PERCENT = 100.0


class Refusal(SystemExit):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def circular(x: np.ndarray, y: float) -> np.ndarray:
    d = np.abs(x - y) % FULL_TURN
    return np.minimum(d, FULL_TURN - d)


def angle_max(poses: np.ndarray, t) -> np.ndarray:
    out = np.zeros(len(poses))
    for f in ANGLE_FIELDS:
        d = np.abs(poses[:, f] - t[f]) if f == PITCH_FIELD else circular(poses[:, f], t[f])
        out = np.maximum(out, d)
    return out


def excluded(pose: np.ndarray, frame_task: np.ndarray, cases_by_task: dict, r: float = R_DEG) -> np.ndarray:
    """Bank-frame mask: True where a same-task case's pose is within r deg (angle_max < r)."""
    near = np.zeros(len(pose), bool)
    for task, poses in cases_by_task.items():
        rows = np.flatnonzero(frame_task == task)
        for p in poses:
            near[rows] |= angle_max(pose[rows], p) < r
    return near


def camera_cases(cases_json: dict) -> dict:
    """{task: {pose}} for every camera-axis test case, task = "<suite>/<task name>"."""
    out: dict = defaultdict(set)
    for suite, rows in cases_json.items():
        for r in rows:
            if r["category"] != spec.CATEGORY:
                continue
            m = spec.NAME.match(r["name"])
            if not m:
                raise Refusal(f"REFUSED: camera case {r['name']} does not parse")
            out[f"{suite}/{m.group(1)}"].add(tuple(int(x) for x in m.groups()[1:]))
    return dict(out)


def check_expected(kept_pct: float, angles: np.ndarray, episodes_kept: int) -> None:
    problems = []
    if abs(kept_pct - EXPECTED_KEPT_PCT) > KEPT_TOL_PT:
        problems.append(f"kept {kept_pct:.3f} % is not {EXPECTED_KEPT_PCT} +- {KEPT_TOL_PT} pt")
    if len(angles) != EXPECTED_PAIRS:
        problems.append(f"{len(angles)} camera-axis (task, pose) pairs, not {EXPECTED_PAIRS}")
    if angles.size and angles.min() < R_DEG:
        problems.append(f"{int((angles < R_DEG).sum())} pairs keep a frame below {R_DEG} deg (min {angles.min()})")
    if episodes_kept != EXPECTED_EPISODES:
        problems.append(f"{episodes_kept} episodes keep a frame, not {EXPECTED_EPISODES}")
    if problems:
        raise Refusal("REFUSED: " + "; ".join(problems))


def run(frame_tags: Path, cases_raw: bytes, out: Path, check_paper: bool) -> dict:
    tags = np.load(frame_tags, allow_pickle=False)
    if not np.array_equal(tags["index"], np.arange(len(tags))):
        raise Refusal("REFUSED: frame_tags rows are not in bank index order 0..N-1")
    pose = np.asarray(tags["pose"], dtype=np.float64)
    episode = np.asarray(tags["episode"]).astype(str)
    task = np.char.rpartition(episode, ":")[:, 0]
    task_names = sorted(set(task.tolist()))
    task_id = {t: i for i, t in enumerate(task_names)}
    frame_task = np.array([task_id[t] for t in task])
    cases = camera_cases(json.loads(cases_raw))
    unknown = sorted(set(cases) - set(task_id))
    if unknown:
        raise Refusal(f"REFUSED: test tasks with no bank frame: {unknown[:3]}")
    by_task = {task_id[t]: poses for t, poses in cases.items()}
    near = excluded(pose, frame_task, by_task)
    keep = ~near

    angles = []
    for t, poses in sorted(by_task.items()):
        rows = np.flatnonzero((frame_task == t) & keep)
        if rows.size == 0:
            raise Refusal(f"REFUSED: task {task_names[t]} keeps no frame")
        angles += [float(angle_max(pose[rows], p).min()) for p in sorted(poses)]
    angles_arr = np.array(angles)
    kept_pct = PERCENT * float(keep.mean())
    episodes_kept = len(np.unique(episode[keep]))
    if check_paper:
        check_expected(kept_pct, angles_arr, episodes_kept)

    out.mkdir(parents=True, exist_ok=True)
    npy = out / "exclusion.npy"
    indices = np.flatnonzero(near).astype(np.int64)
    np.save(npy, indices, allow_pickle=False)
    receipt = {
        "rule": RULE,
        "r_deg": R_DEG,
        "measure": "angle_max: max over yaw, roll, elevation (circular) and pitch (plain) differences, strict <",
        "cases_counted": "camera-axis test cases only, same task; scale not compared",
        "inputs": {
            "frame_tags": {"sha256": sha256(frame_tags.read_bytes())},
            "task_classification_sha256": sha256(cases_raw),
        },
        "bank": {"frames": len(pose), "episodes": len(np.unique(episode)), "tasks": len(task_names)},
        "camera_axis_task_pose_pairs": len(angles),
        "excluded_frames": int(near.sum()),
        "kept_frames": int(keep.sum()),
        "kept_pct": round(kept_pct, 3),
        "episodes_keeping_a_frame": episodes_kept,
        "min_angle_deg_over_pairs": round(float(angles_arr.min()), 3),
        "pairs_below_r": int((angles_arr < R_DEG).sum()),
        "files": {
            "exclusion.npy": {
                "sha256": sha256(npy.read_bytes()),
                "dtype": "int64",
                "count": len(indices),
                "index_space": "bank-local frame index (frame_tags `index`)",
            }
        },
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    ready = {
        "rule": RULE,
        "exclusion_npy_sha256": receipt["files"]["exclusion.npy"]["sha256"],
        "receipt_sha256": sha256((out / "receipt.json").read_bytes()),
        "count": len(indices),
        "index_space": "bank-local frame index (frame_tags `index`)",
    }
    (out / "READY.json").write_text(json.dumps(ready, indent=1) + "\n")
    return receipt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frame-tags", type=Path, required=True)
    p.add_argument("--cases")
    p.add_argument("--fork", type=Path, default=spec.FORK)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-paper-figures", action="store_true")
    a = p.parse_args(argv)
    r = run(a.frame_tags, spec.load_cases(a.cases, a.fork), a.out, a.check_paper_figures)
    print(json.dumps({k: r[k] for k in ("excluded_frames", "kept_frames", "kept_pct", "min_angle_deg_over_pairs")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
