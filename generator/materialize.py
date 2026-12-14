# ABOUTME: Materializes the exact 10,000-case LIBERO-Plus-Plus set from a local LIBERO-Plus checkout
# ABOUTME: and our release-data patches/init states, then verifies every case against cases-hashes.jsonl.gz.
"""Reconstruct the exact frozen LIBERO-Plus-Plus 10,000-case package locally.

Usage:
  python3 generator/materialize.py --libero-plus /path/to/LIBERO-plus --out /path/to/lpp-v1

The script copies nothing unlicensed from this repository: it reads the user's own
LIBERO-Plus checkout (pinned at commit 4976dc30), applies the 3,717 minimal BDDL
patches in release-data/bddl-patches.jsonl.gz to the 40 MIT base LIBERO tasks,
extracts the 1,103 simulator-settled layout initial states from
release-data/layout-inits.tar.gz, writes cases.jsonl.gz and table.jsonl.gz, and
verifies all 10,000 cases byte for byte against cases-hashes.jsonl.gz.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "release-data"
HASHES = HERE / "cases-hashes.jsonl.gz"

EXPECTED_CASES_SHA256 = "ea82d122cb42dd09b6af4da4cf7523e9e2f1b0abc7d9e67bc3bd8a215f25dda2"
EXPECTED_TABLE_SHA256 = "72c90edd4f9284829ad1d9a20bd1d49aa16a2b86526a527c5ddeb4c78fb95a19"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _apply_ops(base_lines: list[str], ops: list) -> bytes:
    out: list[str] = []
    pos = 0
    for _tag, i1, i2, repl in ops:
        out.extend(base_lines[pos:i1])
        out.extend(repl)
        pos = i2
    out.extend(base_lines[pos:])
    return "".join(out).encode("utf-8")


def _safe_extract_tar(tar_path: Path, files_root: Path) -> int:
    count = 0
    root_resolved = files_root.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (files_root / member.name).resolve()
            if not target.is_relative_to(root_resolved):
                raise SystemExit(f"refused path outside output directory: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            target.write_bytes(src.read())
            count += 1
    return count


def materialize(libero_plus: Path, out_dir: Path, copy_upstream: bool = False) -> None:
    if not (libero_plus / "libero/libero/bddl_files").is_dir():
        raise SystemExit(f"not a LIBERO-Plus checkout: {libero_plus}")

    files_root = out_dir / "files"
    files_root.mkdir(parents=True, exist_ok=True)

    # 1. Roster and task table
    for name, want in (("cases.jsonl.gz", EXPECTED_CASES_SHA256), ("table.jsonl.gz", EXPECTED_TABLE_SHA256)):
        src = DATA / name
        dst = out_dir / name
        shutil.copyfile(src, dst)
        got = _sha256(dst)
        if got != want:
            raise SystemExit(f"{name}: sha256 mismatch ({got[:12]} != {want[:12]})")

    # 2. Apply the 3,717 BDDL patches to the 40 MIT base LIBERO tasks
    base_cache: dict[str, list[str]] = {}
    patched = 0
    with gzip.open(DATA / "bddl-patches.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            base_rel = rec["base"]
            if base_rel not in base_cache:
                base_path = libero_plus / base_rel
                if not base_path.is_file():
                    raise SystemExit(f"missing base BDDL in LIBERO-Plus checkout: {base_path}")
                base_cache[base_rel] = base_path.read_text(encoding="utf-8").splitlines(keepends=True)
            data = _apply_ops(base_cache[base_rel], rec["ops"])
            got = hashlib.sha256(data).hexdigest()
            if got != rec["sha256"]:
                raise SystemExit(f"patch sha256 mismatch for {rec['key']}: {got[:12]} != {rec['sha256'][:12]}")
            dst = files_root / rec["relpath"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            patched += 1

    # 3. Extract the 1,103 simulator-settled layout initial states
    inits = _safe_extract_tar(DATA / "layout-inits.tar.gz", files_root)

    # 4. Optionally copy (or verify in place) the remaining 6,283 upstream files
    verified = 0
    copied = 0
    checked_sha: dict[Path, str] = {}
    with gzip.open(HASHES, "rt", encoding="utf-8") as fh:
        for line in fh:
            h = json.loads(line)
            for slot in ("bddl", "init"):
                rel = h[slot]["relpath"]
                want = h[slot]["sha256"]
                local_file = files_root / rel
                if not local_file.is_file():
                    up_file = libero_plus / "libero/libero" / rel
                    if not up_file.is_file():
                        raise SystemExit(f"missing upstream file for {h['key']}: {up_file}")
                    if copy_upstream:
                        local_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(up_file, local_file)
                        copied += 1
                        target = local_file
                    else:
                        target = up_file
                else:
                    target = local_file
                got = checked_sha.get(target)
                if got is None:
                    got = _sha256(target)
                    checked_sha[target] = got
                if got != want:
                    raise SystemExit(f"sha256 mismatch for {h['key']} ({slot}): {got[:12]} != {want[:12]}")
            verified += 1

    mode = f"copied {copied} upstream files into {files_root}" if copy_upstream else f"verified upstream files in {libero_plus}"
    print(f"Materialized LIBERO-Plus-Plus in {out_dir}")
    print(f"  patched BDDLs:  {patched:,}")
    print(f"  layout inits:   {inits:,}")
    print(f"  upstream files: {mode}")
    print(f"  verified cases: {verified:,} / 10,000 (100% SHA-256 match against cases-hashes.jsonl.gz)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--libero-plus",
        type=Path,
        default=Path(os.environ.get("LIBERO_PLUS_REPO", "")),
        help="Path to local sylvestf/LIBERO-plus checkout at commit 4976dc30 (or set LIBERO_PLUS_REPO)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output directory for materialized LIBERO-Plus-Plus files")
    ap.add_argument(
        "--copy-upstream",
        action="store_true",
        help="Also copy the 6,283 unchanged upstream files into --out/files/ for a self-contained folder",
    )
    args = ap.parse_args()
    if not str(args.libero_plus):
        sys.exit("pass --libero-plus /path/to/LIBERO-plus or set LIBERO_PLUS_REPO")
    materialize(args.libero_plus, args.out, copy_upstream=args.copy_upstream)


if __name__ == "__main__":
    main()
