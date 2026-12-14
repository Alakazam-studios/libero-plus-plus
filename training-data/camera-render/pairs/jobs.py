# ABOUTME: The render job sets and the HDF5 pins they need: the renderer check set (C1, corners, 80 train episodes,
# ABOUTME: one val ladder episode per scene class), the val ladder, and the training bank (every train demo + ladders).
"""python3 -m pairs.jobs --out <dir> [--set check|val|bank]

A job renders one episode: the frames it names ("all" kept frames, "moments" at 10/30/50/70/90%, "middle", "first") at
the nominal camera plus its views ("draw": each frame's seeded training view; "ladder": the 24 views; or fixed poses).
Kind "c1" also renders each pose through the fork's own name-encoded path and compares (check C1: the direct camera
path gives the same pixels as the fork's own). The paper's training views are the `bank` set's 1,600 train jobs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cameras.spec import family, load_testset
from cameras.transform import NOMINAL
from pairs import split

C1_POSES = ((75, 0, 100, 0, 0), (330, 15, 100, 0, 0), (0, 0, 200, 0, 0), (0, 0, 100, 350, 352))
DRAW_EXTREMES = [(h, v, 100.0, 0.0, 0.0) for h in (97.5, -97.5) for v in (0.0, 19.5)]
DRAW_EXTREMES += [(0.0, 0.0, 230.0, 0.0, 0.0)] + [(0.0, 0.0, 100.0, r, e) for r in (13.0, -13.0) for e in (13.0, -13.0)]
RUNG_1_5X = [(h, v, 100.0, 0.0, 0.0) for h in (112.5, -112.5) for v in (0.0, 14.5)]
RUNG_1_5X += [(0.0, 0.0, 250.0, 0.0, 0.0)] + [(0.0, 0.0, 100.0, r, e) for r in (15.0, -15.0) for e in (15.0, -15.0)]
VIEWER_TRAIN_PER_TASK = 2
# C1 and corner renders check the renderer and the range; the floor sweep even sets a test camera (S 200). Their split
# is "diagnostic", so a consumer selecting by split never takes them as data; episode_split keeps their source split.
DIAGNOSTIC_KINDS = ("c1", "corner")
DIAGNOSTIC = "diagnostic"
# check C2 found the floor scene's distance corners push the objects out of frame: the sweep in 5-point steps of S
# that the C2 rule shrinks the floor class's distance bound by
FLOOR_PROBLEM = "libero_floor_manipulation"
FLOOR_SWEEP_S = (200.0, 205.0, 210.0, 215.0, 220.0, 225.0, 230.0)


def fixed(poses, label: str) -> list[dict]:
    def fam(p) -> str:
        return "orbit" if p[0] or p[1] else ("distance" if p[2] != NOMINAL[2] else "turn_tilt")

    return [{"pose": [float(x) for x in p], "family": fam(p), "bin": label} for p in poses]


def job(kind: str, split_name: str, task: str, demo: str, problem: str, frames: str, views) -> dict:
    key = split.episode_key(task, demo)
    name = f"{kind}-{key.replace('/', '__').replace(':', '-')}"
    return {
        "name": name,
        "kind": kind,
        "split": DIAGNOSTIC if kind in DIAGNOSTIC_KINDS else split_name,
        "episode_split": split_name,
        "episode": key,
        "task": task,
        "demo": demo,
        "problem": problem,
        "frames": frames,
        "views": views,
    }


def check_set(splits: dict, problems: dict) -> list[dict]:
    first_task: dict[str, str] = {}
    for task in sorted(splits["tasks"]):
        first_task.setdefault(problems[task], task)
    jobs = []
    for problem, task in sorted(first_task.items()):
        demo = splits["tasks"][task]["train"][0]
        c1 = [{"pose": [float(x) for x in p], "family": family(p), "bin": "test_camera"} for p in C1_POSES]
        jobs.append(job("c1", "train", task, demo, problem, "first", c1))
        jobs.append(job("ladder", "val", task, splits["tasks"][task]["val"][0], problem, "moments", "ladder"))
    for task, entry in sorted(splits["tasks"].items()):
        corners = fixed(DRAW_EXTREMES, "draw_extreme_1.3x") + fixed(RUNG_1_5X, "beyond_training")
        if problems[task] == FLOOR_PROBLEM:
            corners += fixed([(0.0, 0.0, dist, 0.0, 0.0) for dist in FLOOR_SWEEP_S], "floor_distance_sweep")
        jobs.append(job("corner", "train", task, entry["train"][0], problems[task], "middle", corners))
        for demo in entry["train"][:VIEWER_TRAIN_PER_TASK]:
            jobs.append(job("train", "train", task, demo, problems[task], "all", "draw"))
    return jobs


def val_ladder(splits: dict, problems: dict) -> list[dict]:
    """Each val episode's 5 moments, the nominal and the 24 ladder views."""
    return [job("ladder", "val", t, d, problems[t], "moments", "ladder") for t, d, _ in split.episodes(splits, "val")]


def bank(splits: dict, problems: dict) -> list[dict]:
    """Every train episode (all kept frames, each with its seeded draw), then the val and test ladders. The floor
    class's test ladders come first, so the driver's smoke (the first job of each kind and class) holds a test ladder
    as well as val ones (the test dataset's episodes then start with that class)."""
    train = [job("train", "train", t, d, problems[t], "all", "draw") for t, d, _ in split.episodes(splits, "train")]
    val, test = (
        [job("ladder", name, t, d, problems[t], "moments", "ladder") for t, d, _ in split.episodes(splits, name)]
        for name in ("val", "test")
    )
    floor_test = [j for j in test if j["problem"] == FLOOR_PROBLEM]
    return train + floor_test + val + [j for j in test if j["problem"] != FLOOR_PROBLEM]


JOB_SETS = {"check": check_set, "val": val_ladder, "bank": bank}


def hdf5_rows(splits: dict, jobs: list[dict]) -> list[str]:
    """sha256 and relpath of each HDF5 file the jobs read (fetch them from the LIBERO release, then check)."""
    tasks = sorted({j["task"] for j in jobs})
    return [f"{splits['tasks'][t]['sha256']}\t{splits['tasks'][t]['hdf5']}" for t in tasks]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--set", choices=sorted(JOB_SETS), default="bank")
    a = ap.parse_args(argv)
    splits = split.load()
    jobs = JOB_SETS[a.set](splits, load_testset()["problems"])
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise SystemExit("REFUSED: two jobs share a name")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    (a.out / "hdf5.tsv").write_text("".join(r + "\n" for r in hdf5_rows(splits, jobs)))
    (a.out / "jobset").write_text(a.set + "\n")
    kinds = {k: sum(j["kind"] == k for j in jobs) for k in ("c1", "corner", "train", "ladder")}
    print(json.dumps({"set": a.set, "jobs": len(jobs), **kinds, "hdf5": len(hdf5_rows(splits, jobs))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
