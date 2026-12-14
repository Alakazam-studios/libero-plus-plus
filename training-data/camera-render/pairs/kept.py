# ABOUTME: Host step of the render job: each job's kept frames (openvla's pinned no-op filter, pairs/noop.py), its
# ABOUTME: instruction and its bddl from the LIBERO HDF5; refuses a file whose demos differ from demo_0..demo_49.
"""python3 -m pairs.kept --jobs jobs.json --hdf5-dir <LIBERO HDF5 root> --out kept.json

<LIBERO HDF5 root> holds <suite>/<task>_demo.hdf5 as listed in pairs/libero-source-files.json (check the sha256)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
from pairs.noop import filtered_kept_indices
from pairs.split import DEMOS_PER_TASK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--jobs", "--hdf5-dir", "--out"):
        ap.add_argument(flag, required=True, type=Path)
    a = ap.parse_args(argv)
    tasks = json.loads(Path(__file__).with_name("splits.json").read_text())["tasks"]
    out: dict[str, dict] = {}
    for j in json.loads(a.jobs.read_text()):
        rel = tasks[j["task"]]["hdf5"]
        with h5py.File(str(a.hdf5_dir / rel), "r") as f:
            demos = sorted(f["data"].keys(), key=lambda d: int(d.split("_")[1]))
            if demos != [f"demo_{i}" for i in range(DEMOS_PER_TASK)]:
                raise SystemExit(f"REFUSED: {rel} holds {len(demos)} demos, not demo_0..demo_{DEMOS_PER_TASK - 1}")
            kept = filtered_kept_indices(f["data"][j["demo"]]["actions"][()])
            info = json.loads(f["data"].attrs["problem_info"])
            bddl = str(f["data"].attrs["bddl_file_name"]).split("bddl_files/")[-1]
        out[j["episode"]] = {"kept": kept, "instruction": info["language_instruction"], "bddl": bddl}
    a.out.write_text(json.dumps(out) + "\n")
    print(json.dumps({"episodes": len(out), "kept_frames": sum(len(v["kept"]) for v in out.values())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
