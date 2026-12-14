# ABOUTME: Writes the episode split of the original LIBERO demos (40 train / 5 val / 5 test per task, seeded per task)
# ABOUTME: as splits.json, with each task's HDF5 file pin; the job sets (pairs/jobs.py) read these lists.
"""python3 -m pairs.split [--write]

libero-source-files.json lists the 40 LIBERO HDF5 files (relpath, sha256, size) the split was built from. Each file
holds demo_0..demo_49; the render job refuses a file whose demos differ (pairs/kept.py). Without --write it checks
that the committed splits.json equals the derivation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SPLITS = Path(__file__).resolve().parent / "splits.json"
SOURCES = SPLITS.with_name("libero-source-files.json")
DEMOS_PER_TASK = 50
SIZES = {"train": 40, "val": 5, "test": 5}
SPLIT_SEED = 20260929
TASKS = 40
SUFFIX = "_demo.hdf5"


def episode_key(task: str, demo: str) -> str:
    return f"{task}:{demo}"


def build(files: list[dict]) -> dict:
    if len(files) != TASKS:
        raise SystemExit(f"REFUSED: {len(files)} HDF5 files, expected {TASKS}")
    tasks = {}
    for index, f in enumerate(sorted(files, key=lambda f: f["relpath"])):
        task = f["relpath"][: -len(SUFFIX)]
        order = np.random.default_rng([SPLIT_SEED, index]).permutation(DEMOS_PER_TASK)
        demos = [f"demo_{i}" for i in order]
        cut = np.cumsum([0, *SIZES.values()])
        entry = {"hdf5": f["relpath"], "sha256": f["sha256"], "size": f["size"]}
        entry.update(
            {
                name: sorted(demos[cut[i] : cut[i + 1]], key=lambda d: int(d.split("_")[1]))
                for i, name in enumerate(SIZES)
            }
        )
        tasks[task] = entry
    return {"seed": SPLIT_SEED, "demos_per_task": DEMOS_PER_TASK, "sizes": SIZES, "tasks": tasks}


def episodes(splits: dict, split: str) -> list[tuple[str, str, str]]:
    """(task, demo, episode key) of one split, in task order then demo order."""
    return [(t, d, episode_key(t, d)) for t, e in sorted(splits["tasks"].items()) for d in e[split]]


def load() -> dict:
    return json.loads(SPLITS.read_text())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    text = json.dumps(build(json.loads(SOURCES.read_text())["files"]), indent=1, sort_keys=True) + "\n"
    if a.write:
        SPLITS.write_text(text)
    elif SPLITS.read_text() != text:
        raise SystemExit(f"REFUSED: {SPLITS} differs from the derivation")
    print(json.dumps({"result": "PASS", "tasks": TASKS, **SIZES}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
