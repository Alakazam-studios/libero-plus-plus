# ABOUTME: Final layout roster after candidate preflights: each failed slot of the previous draw takes its lowest-ranked
# ABOUTME: passing candidate in place (same classification id), passes carry their banked init; reruns the blind gate.
"""Builds the roster that is frozen (draw v16 on). Never deletes; refuses an existing --out.

A candidate's own classification id (its row number in its round) never reaches the roster: the pick takes the failed
case's id, and the build refuses a roster whose ids differ from the previous draw's in place or repeat.

Example (draw v16):
  uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml --with rapidfuzz
    --with pulp==2.9.0 python finalize.py --prev draw-v15b --cand cand-r1
    --failed failures.txt --passed pass-r1.txt --out draw-v16 --bank preflight-v1 pf15/bank pf15/k5/merged"""

import argparse
import collections
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build

LAYOUT = "Objects Layout"


def check_ids(prev, rows, unfilled):
    """Every row keeps the previous draw's classification id in place (unfilled slots dropped); no id repeats."""
    kept = [r for r in prev if r["key"] not in set(unfilled)]
    if len(kept) != len(rows):
        raise ValueError(f"{len(rows)} rows for {len(kept)} kept places")
    moved = [b["key"] for a, b in zip(kept, rows, strict=True) if a["classification"] != b["classification"]]
    if moved:
        raise ValueError(f"classification id moved on {len(moved)} rows, first {moved[0]}")
    ids = [y["classification"]["id"] for y in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate classification id")


def pick(prev, failed, passed, cands, meta):
    """(rows, unfilled, stats): each failed case replaced by its lowest-ranked passing candidate, with its id."""
    unknown = passed - set(cands)
    if unknown:
        raise ValueError(f"{len(unknown)} PASS keys are not candidates, first {sorted(unknown)[0]}")
    best = {}
    for k in sorted(passed, key=lambda k: meta[k]["rank"]):
        best.setdefault(meta[k]["replaces"], k)
    rows, unfilled, stats = [], [], collections.Counter()
    for r in prev:
        if r["key"] in failed:
            k = best.get(r["key"])
            if k is None:
                unfilled.append(r["key"])
                continue
            y = json.loads(json.dumps(cands[k]))
            y["classification"] = r["classification"]
            y["magnitude"]["source"] = y["source"]
            rows.append(y)
            stats[f"rank {meta[k]['rank']}"] += 1
        else:
            rows.append(json.loads(json.dumps(r)))
    return rows, unfilled, stats


def finalize(prev_dir, cand_dirs, failed_p, pass_ps, out, banks):
    if out.exists():
        raise FileExistsError(out)
    inits = {}
    for b in banks:
        inits.update(build.layout_inits(b))
    prev = [json.loads(x) for x in (prev_dir / "cases.jsonl").read_text().splitlines()]
    failed = set(failed_p.read_text().split())
    passed = {k for p in pass_ps for k in p.read_text().split()}
    cands, meta, home = {}, {}, {}
    for d in cand_dirs:
        for x in (d / "cases.jsonl").read_text().splitlines():
            y = json.loads(x)
            if y["key"] in cands:
                raise ValueError(f"candidate in two rounds: {y['key']}")
            cands[y["key"]], home[y["key"]] = y, d
        meta |= json.loads((d / "candidates.json").read_text())
    rows, unfilled, stats = pick(prev, failed, passed, cands, meta)
    for y in rows:
        rel = y["initial_state"]["bank_relpath"]
        if y["axis"] == LAYOUT and y["source"] == "extended" and rel in inits:
            y["initial_state"]["bank_sha256"] = inits[rel][0]
            y["preflight_needed"] = []
    check_ids(prev, rows, unfilled)
    stats["preflight still needed"] = sum(1 for y in rows if y["preflight_needed"])
    stats["unfilled slots"] = len(unfilled)
    # the tree: the previous draw's files minus the failed cases' BDDLs, plus the chosen BDDLs and every banked init
    drop = {r["bddl"]["relpath"] for r in prev if r["key"] in failed}
    for p in sorted(prev_dir.rglob("*")):
        rel = p.relative_to(prev_dir)
        if p.is_file() and rel.parts[0] in ("bddl_files", "init_files") and str(rel) not in drop:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out / rel)
    for y in rows:
        if y["key"] in cands:
            shutil.copyfile(home[y["key"]] / y["bddl"]["relpath"], out / y["bddl"]["relpath"])
        rel = y["initial_state"]["bank_relpath"]
        if y["axis"] == LAYOUT and rel in inits:
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inits[rel][1], out / rel)
            if build.sha256_file(out / rel) != y["initial_state"]["bank_sha256"]:
                raise ValueError(f"init {rel} differs from its bank")
        path = out / y["bddl"]["relpath"]
        if path.exists() and build.sha256_file(path) != y["bddl"]["sha256"]:
            raise ValueError(f"BDDL {path} differs from its row")
    text = "".join(json.dumps(y) + "\n" for y in rows)
    (out / "cases.jsonl").write_text(text)
    with gzip.GzipFile(out / "cases.jsonl.gz", "wb", mtime=0) as f:  # mtime 0: same bytes on every rebuild
        f.write(text.encode())
    shutil.copyfile(prev_dir / "tasks.json", out / "tasks.json")
    manifest = {
        str(p.relative_to(out)): build.sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.relative_to(out).parts[0] in ("bddl_files", "init_files")
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "unfilled.txt").write_text("".join(k + "\n" for k in unfilled))
    world = build.World(out)
    fails, report = build.blind_gate(world, [y["magnitude"] for y in rows])
    summary = {
        "cases": len(rows),
        "stats": dict(stats),
        "blind_gate": "PASS" if not fails else "REFUSED",
        "failures": fails,
        "layout_tv": {k: v for k, v in report["tv"].items() if "layout" in k or "distractor" in k},
        "sha256": {
            n: hashlib.sha256((out / n).read_bytes()).hexdigest()
            for n in ("cases.jsonl", "cases.jsonl.gz", "manifest.json")
        },
    }
    (out / "finalize-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prev", type=Path, required=True, help="the previous draw's dir (cases.jsonl, files)")
    ap.add_argument("--cand", type=Path, nargs="+", required=True, help="candidate dirs, one per round")
    ap.add_argument("--failed", type=Path, required=True, help="the previous draw's failed case keys, one per line")
    ap.add_argument("--passed", type=Path, nargs="+", required=True, help="passing candidate keys, one per line")
    ap.add_argument("--out", type=Path, required=True, help="the new draw's dir (must not exist)")
    ap.add_argument("--bank", type=Path, nargs="+", required=True, help="preflight copies (results, manifest, inits)")
    args = ap.parse_args(argv)
    summary = finalize(args.prev, args.cand, args.failed, args.passed, args.out, args.bank)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
