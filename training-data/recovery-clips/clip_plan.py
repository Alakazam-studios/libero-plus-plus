# ABOUTME: Flattens the per-seed recovery recordings into one directory for build_rft_dataset.py --clips, keeping only
# ABOUTME: episodes with a recovery log, and prints the clip plan (clip frames and steer-back frames as mix shares).
"""Usage: clip_plan.py RECORDINGS_DIR LOGS_DIR FLAT_DIR FRAMES COPIES BASE_INFO_JSON

RECORDINGS_DIR/<seed>/ep_*.npz are the recorder's successes (teacher mode), LOGS_DIR/<seed>/*.jsonl the recovery
teacher's logs (one line per finished recovery: steps, delta). An episode is joined to its log by its rounded
robot-start offset; one with no log is dropped, and the run fails if more than 1 % have none. FLAT_DIR gets one symlink
per kept episode. BASE_INFO_JSON is the base LeRobot dataset's meta/info.json (its total_frames).

Stage 1 ran it with FRAMES 25 and COPIES 4 and printed: "clip plan: 6480 episodes (no servo log: 0) x 4 copies of the
first 25 frames = 648000 frames = 0.225 of the mix; steer-back frames 212464 = 0.074 of all frames"."""
import glob
import json
import os
import pathlib
import sys

import numpy as np

src, servo_dir, dst = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
F, K, f0 = int(sys.argv[4]), int(sys.argv[5]), json.load(open(sys.argv[6]))["total_frames"]
servo = {}
for f in glob.glob(f"{servo_dir}/*/*.jsonl"):
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            servo[tuple(round(v, 9) for v in r["delta"])] = r["steps"]
dst.mkdir(parents=True)
n = clip = steer = miss = 0
for f in sorted(src.glob("*/ep_*.npz")):
    with np.load(f) as z:
        m = json.loads(bytes(z["meta"]).decode())
        T = len(z["action"])
    s = servo.get(tuple(round(v, 9) for v in m["robot_rest_delta"]))
    if s is None:
        miss += 1
        continue
    os.symlink(f, dst / f"ep_{f.parent.name}_{f.name[3:]}")
    n += 1
    clip += min(T, F)
    steer += min(s, F)
if miss > n // 100:
    raise SystemExit(f"{miss} episodes have no servo log")
tot = f0 + K * clip
print(
    f"clip plan: {n} episodes (no servo log: {miss}) x {K} copies of the first {F} frames = {K * clip} frames = "
    f"{K * clip / tot:.3f} of the mix; steer-back frames {K * steer} = {K * steer / tot:.3f} of all frames"
)
