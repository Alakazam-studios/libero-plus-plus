# ABOUTME: Merges recorded rollouts into a copy of the LIBERO-Plus LeRobot v2.1 dataset; with --clips it
# ABOUTME: appends the first FRAMES frames of each recording COPIES times (stage 1: 25 frames x 4 copies).
"""Adapted from the LIBERO-Plus RL recovery pipeline (unchanged code).

Merge recorded successful rollouts into a copy of the LIBERO-Plus LeRobot v2.1 dataset (filtered self-training).

Original episodes are file-level symlinks (indices unchanged); recorded episodes are appended after them with the
original parquet schema, LeRobot's own AV1 settings (libsvtav1, g=2, crf=30, yuv420p, 20 fps) and LeRobot-style
per-episode stats, so the openpi/LeRobot loader cannot tell them apart. Every recorded episode's instruction must be
one of the 40 original tasks.
Usage: build_rft_dataset.py ORIG_DIR OUT_DIR NPZ_DIR[@K] [NPZ_DIR[@K]...] [--max-episodes N] [--repeat K]
  --repeat K appends each recorded episode K times (upweights the new data in a frame-uniform sampler); a directory
  given as DIR@K uses its own K instead.
"""
import argparse, glob, json, os, shutil
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

p = argparse.ArgumentParser()
p.add_argument("orig"); p.add_argument("out"); p.add_argument("npz_dirs", nargs="+")
p.add_argument("--max-episodes", type=int, default=0); p.add_argument("--repeat", type=int, default=1)
p.add_argument("--paraphrases", default=None, help="JSON {canonical task: [rewrites]}: duplicate a fraction of original episodes under rewritten prompts")
p.add_argument("--para-fraction", type=float, default=0.3); p.add_argument("--seed", type=int, default=0)
p.add_argument("--clips", nargs=3, action="append", default=[], metavar=("DIR", "FRAMES", "COPIES"),
               help="also append the first FRAMES frames of each recording in DIR as COPIES short episodes (makes a short "
                    "behaviour at the start of an episode, e.g. the robot-init re-centring, a larger share of frames)")
a = p.parse_args()
FPS, CHUNK = 20, 1000
info = json.load(open(f"{a.orig}/meta/info.json"))
assert info["codebase_version"] == "v2.1" and info["fps"] == FPS and info["chunks_size"] == CHUNK
tasks = [json.loads(l) for l in open(f"{a.orig}/meta/tasks.jsonl")]
task_index = {" ".join(t["task"].split()).lower(): t["task_index"] for t in tasks}
n0, f0 = info["total_episodes"], info["total_frames"]
schema = pq.read_schema(f"{a.orig}/data/chunk-000/episode_000000.parquet")

if os.path.exists(a.out):
    raise SystemExit(f"{a.out} exists; refusing to overwrite")
os.makedirs(f"{a.out}/meta")
# originals: symlink every data/video file so the new chunk dirs can also hold appended episodes
for src in glob.glob(f"{a.orig}/data/chunk-*/*.parquet") + glob.glob(f"{a.orig}/videos/chunk-*/*/*.mp4"):
    dst = os.path.join(a.out, os.path.relpath(src, a.orig)); os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.symlink(os.path.realpath(src), dst)
tasks_out = open(f"{a.out}/meta/tasks.jsonl", "w"); tasks_out.write(open(f"{a.orig}/meta/tasks.jsonl").read())
episodes = open(f"{a.out}/meta/episodes.jsonl", "w"); episodes.write(open(f"{a.orig}/meta/episodes.jsonl").read())
stats_f = open(f"{a.out}/meta/episodes_stats.jsonl", "w"); stats_f.write(open(f"{a.orig}/meta/episodes_stats.jsonl").read())


def language_of(meta):
    """The benchmark task name, as the policy is prompted at eval: the scene file's stem without LIBERO-10's
    SCENE prefix (the bddl's own (:language ...) wording differs, e.g. 'akita black bowl')."""
    import re
    stem = os.path.basename(meta["bddl_file_name"]).rsplit(".", 1)[0]
    stem = re.sub(r"^[A-Z0-9_]*SCENE\d+_", "", stem)
    return " ".join(stem.replace("_", " ").split()).lower()


def vec_stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [len(x)]}


def img_stats(frames):
    idx = np.linspace(0, len(frames) - 1, min(100, len(frames))).astype(int)  # LeRobot samples ~100 frames
    x = frames[idx].astype(np.float64) / 255.0  # (n,h,w,3)
    per = lambda f: [[[float(v)]] for v in f(x, axis=(0, 1, 2))]
    return {"min": per(np.min), "max": per(np.max), "mean": per(np.mean), "std": per(np.std), "count": [len(idx)]}


def encode(frames, path):
    import av
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with av.open(path, "w") as out:
        s = out.add_stream("libsvtav1", FPS, options={"g": "2", "crf": "30"})
        s.pix_fmt, s.width, s.height = "yuv420p", frames.shape[2], frames.shape[1]
        for fr in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)


def dir_repeat(spec):
    d, _, k = spec.rpartition("@") if "@" in spec else (spec, "", "")
    return d, int(k) if k else a.repeat


files = sorted((f, k, 0) for d, k in map(dir_repeat, a.npz_dirs) for f in glob.glob(f"{d}/ep_*.npz"))
if a.max_episodes:
    files = files[: a.max_episodes]
files += sorted((f, int(copies), int(frames)) for d, frames, copies in a.clips for f in glob.glob(f"{d}/ep_*.npz"))
task_name = {t["task_index"]: t["task"] for t in tasks}
# assign indices in order first (cheap: read only action + meta), then encode episodes in parallel
plan, unknown, ep, frame = [], {}, n0, f0
for path, repeat, limit in files:
    with np.load(path) as z:
        meta = json.loads(bytes(z["meta"]).decode()); T = len(z["action"])
    T = min(T, limit) if limit else T
    lang = language_of(meta)
    if lang not in task_index:
        unknown[lang] = unknown.get(lang, 0) + 1; continue
    for _ in range(repeat):
        plan.append((path, ep, frame, T, task_index[lang])); ep += 1; frame += T


def snap(action):
    """Dataset gripper actions are exactly -1/+1; recorded policy outputs are continuous (~ +-1.02)."""
    a = action.astype(np.float32).copy(); a[:, -1] = np.where(a[:, -1] >= 0, 1.0, -1.0); return a


def build(item):
    path, e, fr0, T, ti = item
    with np.load(path) as f:  # a clip keeps the first T frames
        z = {k: (f[k] if k == "meta" else f[k][:T]) for k in f.files}
    chunk = e // CHUNK
    cols = {"observation.state": pa.array(z["state"].astype(np.float32).tolist(), type=schema.field("observation.state").type),
            "action": pa.array(snap(z["action"]).tolist(), type=schema.field("action").type),
            "timestamp": pa.array((np.arange(T) / FPS).astype(np.float32)),
            "frame_index": pa.array(np.arange(T, dtype=np.int64)),
            "episode_index": pa.array(np.full(T, e, np.int64)),
            "index": pa.array(np.arange(fr0, fr0 + T, dtype=np.int64)),
            "task_index": pa.array(np.full(T, ti, np.int64))}
    dpath = f"{a.out}/data/chunk-{chunk:03d}/episode_{e:06d}.parquet"; os.makedirs(os.path.dirname(dpath), exist_ok=True)
    pq.write_table(pa.table(cols, schema=schema), dpath)
    for key, arr in (("observation.images.front", z["front"]), ("observation.images.wrist", z["wrist"])):
        encode(arr, f"{a.out}/videos/chunk-{chunk:03d}/{key}/episode_{e:06d}.mp4")
    st = {"observation.images.front": img_stats(z["front"]), "observation.images.wrist": img_stats(z["wrist"]),
          "observation.state": vec_stats(z["state"]), "action": vec_stats(snap(z["action"])),
          "timestamp": vec_stats((np.arange(T) / FPS)[:, None]), "frame_index": vec_stats(np.arange(T)[:, None]),
          "episode_index": vec_stats(np.full((T, 1), e)), "index": vec_stats(np.arange(fr0, fr0 + T)[:, None]),
          "task_index": vec_stats(np.full((T, 1), ti))}
    return (json.dumps({"episode_index": e, "tasks": [task_name[ti]], "length": T}),
            json.dumps({"episode_index": e, "stats": st}))


from multiprocessing import Pool
with Pool(int(os.environ.get("RFT_WORKERS", "32"))) as pool:
    for ep_line, st_line in pool.imap(build, plan, chunksize=4):  # imap keeps episode order for the jsonl files
        episodes.write(ep_line + "\n"); stats_f.write(st_line + "\n")
added = len(plan)
# instruction augmentation: duplicate a seeded fraction of ORIGINAL episodes under a rewritten prompt (new task entries);
# parquet copied with re-indexed columns, videos symlinked (identical frames and timestamps), stats copied + re-indexed
para_added = 0
if a.paraphrases:
    para = {" ".join(k.split()).lower(): v for k, v in json.load(open(a.paraphrases)).items() if not k.startswith("_")}
    assert set(para) == set(task_index), "paraphrase file must cover exactly the 40 tasks"
    next_ti = len(tasks); para_ti = {}
    for canon, rewrites in sorted(para.items()):
        for r in rewrites:
            para_ti[(canon, r)] = next_ti; tasks_out.write(json.dumps({"task_index": next_ti, "task": r}) + "\n"); next_ti += 1
    rng = np.random.default_rng(a.seed)
    orig_eps = [json.loads(l) for l in open(f"{a.orig}/meta/episodes.jsonl")]
    orig_stats = {json.loads(l)["episode_index"]: json.loads(l)["stats"] for l in open(f"{a.orig}/meta/episodes_stats.jsonl")}
    pick = sorted(rng.choice(len(orig_eps), size=int(a.para_fraction * len(orig_eps)), replace=False).tolist())
    for oi in pick:
        oe = orig_eps[oi]; canon = " ".join(oe["tasks"][0].split()).lower(); rewrite = para[canon][int(rng.integers(len(para[canon])))]
        ti = para_ti[(canon, rewrite)]; T = oe["length"]; src_chunk, chunk = oi // CHUNK, ep // CHUNK
        t = pq.read_table(f"{a.orig}/data/chunk-{src_chunk:03d}/episode_{oi:06d}.parquet")
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", pa.array(np.full(T, ep, np.int64)))
        t = t.set_column(t.schema.get_field_index("index"), "index", pa.array(np.arange(frame, frame + T, dtype=np.int64)))
        t = t.set_column(t.schema.get_field_index("task_index"), "task_index", pa.array(np.full(T, ti, np.int64)))
        dpath = f"{a.out}/data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"; os.makedirs(os.path.dirname(dpath), exist_ok=True)
        pq.write_table(t, dpath)
        for key in ("observation.images.front", "observation.images.wrist"):
            dst = f"{a.out}/videos/chunk-{chunk:03d}/{key}/episode_{ep:06d}.mp4"; os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.realpath(f"{a.orig}/videos/chunk-{src_chunk:03d}/{key}/episode_{oi:06d}.mp4"), dst)
        st = json.loads(json.dumps(orig_stats[oi]))
        st["episode_index"] = vec_stats(np.full((T, 1), ep)); st["index"] = vec_stats(np.arange(frame, frame + T)[:, None])
        st["task_index"] = vec_stats(np.full((T, 1), ti))
        episodes.write(json.dumps({"episode_index": ep, "tasks": [rewrite], "length": T}) + "\n")
        stats_f.write(json.dumps({"episode_index": ep, "stats": st}) + "\n")
        ep += 1; frame += T; para_added += 1
    info["total_tasks"] = next_ti
tasks_out.close()
episodes.close(); stats_f.close()
info.update(total_episodes=ep, total_frames=frame, total_videos=2 * ep, total_chunks=(ep + CHUNK - 1) // CHUNK,
            splits={"train": f"0:{ep}"})
json.dump(info, open(f"{a.out}/meta/info.json", "w"), indent=4)
receipt = {"orig_episodes": n0, "orig_frames": f0, "appended_episodes": added, "paraphrase_episodes": para_added, "appended_frames": frame - f0,
           "recorded_files": len(files), "repeat": {d: k for d, k in map(dir_repeat, a.npz_dirs)}, "clips": a.clips, "unknown_language": unknown, "total_episodes": ep, "total_frames": frame}
json.dump(receipt, open(f"{a.out}/meta/rft_receipt.json", "w"), indent=1)
print(json.dumps(receipt))
