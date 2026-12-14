# Camera re-render generator

This folder generates the re-rendered camera views of stage 2 (paper, Methods, second stage, and Table "Training data
by source and stage"). It takes the 1,600 LIBERO training demonstrations (40 tasks x 40 demos). It draws a new camera
pose for every kept frame and re-renders the recorded MuJoCo state from that pose. It then excludes every frame within
10 deg of a same-task LIBERO-Plus test camera.

On the paper's bank these steps gave the following counts:

- 270,685 rendered frames.
- 125,079 frames excluded (46.2 %).
- 145,606 frames kept (53.8 %).

We do not redistribute the rendered frames. To get them, run these generators on your own LIBERO and LIBERO-Plus
checkouts.

## Files

| file | what it does |
|---|---|
| `cameras/transform.py` | The LIBERO-Plus fork's five-step agentview camera transform (vertical, horizontal, scale, roll, end tilt), reimplemented for real-valued poses. Integer poses give the fork's exact values. |
| `cameras/spec.py` | Derives the 451 test camera poses again from the LIBERO-Plus case list and the fork, refuses on any mismatch, and writes `testset.json`. |
| `cameras/testset.json` | The 451 distinct test camera poses `[H, V, S, R, E]` (the 450 of the 1,599 camera test cases, plus the nominal pose), each of the 40 LIBERO tasks' scene class, the case-list sha256 and the fork commit. It holds no case names. |
| `cameras/sample.py` | The training camera draws (one family per view, seeded by episode and frame) and the 24-view validation and test ladder. A draw that sets a test camera exactly is drawn again. |
| `cameras/test_cameras.py` | Checks `transform.camera` against the fork's own `_setup_camera` code, the derivation of `testset.json`, and the sampler's shares, uniformity, seeding and redraws. |
| `pairs/split.py`, `pairs/splits.json`, `pairs/libero-source-files.json` | The seeded episode split of the 50 LIBERO demos per task (40 train / 5 val / 5 test) and the sha256 of the 40 source HDF5 files. |
| `pairs/jobs.py` | The render job sets. `--set bank` is the paper's set: 1,600 train jobs (every kept frame, each with its own drawn view) and 400 val/test ladder jobs. `--set check` and `--set val` are renderer checks. |
| `pairs/noop.py` | openvla's no-op action filter (MIT, pinned commit). Its kept rows are the frames of the LeRobot LIBERO datasets. |
| `pairs/kept.py` | The kept frames, instruction and scene file of each job, from the HDF5. |
| `pairs/render.py` | The scene reader the driver calls (`make_env`, `restore`, `align_fixtures`, `agentview_pose`, `read_frame`, `RES` = 256 px). |
| `pairs/driver.py` | Renders each job's kept states at the nominal camera and at its drawn views. Checks that the wrist image and the robot state are bit-identical across views. Writes one npz and one receipt per job. |
| `pairs/exclusion.py` | The stage-2 exclusion. It lists the bank frames within 10 deg of a same-task camera test case. It writes the `exclusion.npy`, `receipt.json` and `READY.json` that `encoder-stage/hooks/build_mix.py` reads. |
| `pairs/test_exclusion.py` | The exclusion rule on constructed poses, the paper-figure guard, and an end-to-end run. |

## The exclusion rule

A bank frame is excluded when a camera test case of the same task has a pose closer than 10 deg to the frame's pose.
The distance is the largest of four angle-field differences:

- yaw H, roll R and elevation E, compared modulo 360 deg;
- pitch V, compared as a plain difference.

The comparison is strict (`< 10`), so a frame exactly 10 deg away is kept. Scale S is not compared. Every
distance-only draw has H = V = R = E = 0, the same angles as a distance test case. So no distance-only view is
kept: on the paper's bank, all 52,963 frames of that family were excluded. The "10 deg" is a distance between pose
fields, not a geodesic angle between the two cameras.

## Requirements and environment variables

- Python with numpy and scipy (`cameras/*`, `pairs/split.py`, `pairs/jobs.py`, `pairs/exclusion.py`). h5py for
  `pairs/kept.py`. MuJoCo 3.2.3, h5py and the fork for the driver. pytest for the tests. Run from this folder with
  `PYTHONPATH=.`, so that `cameras` and `pairs` import.
- `LIBERO_PLUS_FORK`: your checkout of the LIBERO-Plus simulator fork (https://github.com/sylvestf/LIBERO-plus) at
  commit `4976dc30028e805ff8094b55501d532c48fec182`, with its assets. The default is `./LIBERO-plus`. `spec.py`,
  `exclusion.py` and `test_cameras.py` read the case list from it
  (`libero/libero/benchmark/task_classification.json`, sha256 `faa87cce...a999e6`). `--fork` and `--cases`
  override it.
- The LIBERO demonstration HDF5 files from the LIBERO release, laid out as `<suite>/<task>_demo.hdf5`. Check them
  against `pairs/libero-source-files.json`. We do not redistribute them.

## Run

```
cd camera-render
export PYTHONPATH=. LIBERO_PLUS_FORK=/path/to/LIBERO-plus
python3 -m cameras.spec                       # checks testset.json against the fork
python3 -m pairs.split                        # checks splits.json against libero-source-files.json
python3 -m pairs.jobs --set bank --out work   # 1,600 train + 400 ladder jobs
python3 -m pairs.kept --jobs work/jobs.json --hdf5-dir /path/to/libero-hdf5 --out work/kept.json
MUJOCO_GL=osmesa python3 -m pairs.driver --jobs work/jobs.json --kept work/kept.json \
  --hdf5-dir /path/to/libero-hdf5 --splits pairs/splits.json --out work/render --workers 8
python3 -m pairs.exclusion --frame-tags <bank>/meta/frame_tags.npy --out work/exclusion --check-paper-figures
python3 -m pytest cameras/test_cameras.py pairs/test_exclusion.py
```

The driver needs about 2.6 GB of memory per worker. It runs each job in a fresh process, because the renderer leaks
memory per process.

## Not in this folder

- The step that turns the driver's npz files into the LeRobot v2.1 bank dataset is not released. That bank has the
  base dataset's features, plus `observation.images.front_nominal` and `meta/frame_tags.npy`. `exclusion.py` and
  `build_mix.py` read `frame_tags.npy`: one row per bank frame, in bank index order, with fields `index`, `episode`
  (`<suite>/<task>:demo_k`), `episode_index`, `pose` (5 floats), `camera` (7 floats: position and wxyz quaternion),
  `family`, `bin` and `split`. The train episodes follow the order of the train jobs in `jobs.json`, one episode per
  job, one row per kept frame. In each row, `front` is the drawn view and `front_nominal` is the nominal view.
- The bank's `meta/parity_receipt.json` is not released either. It is the frame-by-frame comparison of the bank with
  the LIBERO-Plus training frames that `build_mix.py` checks.
