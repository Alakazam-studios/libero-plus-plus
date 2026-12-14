# ABOUTME: Writes the per-case hash table of the frozen LIBERO-Plus-Plus package (cases-hashes.jsonl.gz): per case
# ABOUTME: its key, classification id, the sha256 of its BDDL, init file, roster row and table row, and the init row.
"""Reads a frozen package folder (freeze.py's output) and writes ONE gzip file; never uploads, never deletes.

The package must match the frozen pins (cases, table and MANIFEST sha256 in FROZEN below), or the script refuses.
Every file sha256 is recomputed from the bytes in files/ and must equal both MANIFEST.json and the roster row.
Rows are sorted by (key, classification id), JSON is canonical (sorted keys, compact) and gzip mtime is 0, so two
runs give the same bytes. Prints counts and digests only: no key, name or instruction text.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

FROZEN = {
    "cases.jsonl.gz": "ea82d122cb42dd09b6af4da4cf7523e9e2f1b0abc7d9e67bc3bd8a215f25dda2",
    "table.jsonl.gz": "72c90edd4f9284829ad1d9a20bd1d49aa16a2b86526a527c5ddeb4c78fb95a19",
    "MANIFEST.json": "e8ced40bf22453c048b591f9d9e538d85f178eb3e455e2f85b5f3265d9181af5",
}
SCHEMA = "libero-plus-plus-case-hashes/v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_rows(package: Path, pins: dict[str, str]) -> list[dict]:
    for name, want in pins.items():
        got = sha256_bytes((package / name).read_bytes())
        if got != want:
            raise SystemExit(f"refused: {name} sha256 {got[:8]} is not the frozen {want[:8]}")
    cases = read_jsonl_gz(package / "cases.jsonl.gz")
    table = {(t["suite"], t["name"]): t for t in read_jsonl_gz(package / "table.jsonl.gz")}
    manifest = json.loads((package / "MANIFEST.json").read_text())["files"]
    file_sha: dict[str, str] = {}
    rows = []
    for case in cases:
        entry = table.get((case["suite"], case["case_name"]))
        if entry is None or entry["task_id"] != case["classification"]["id"]:
            raise SystemExit("refused: a roster row has no table row with its classification id")
        hashed = {}
        for kind, relpath, recorded in (
            ("bddl", case["bddl"]["relpath"], case["bddl"]["sha256"]),
            (
                "init",
                case["initial_state"]["bank_relpath"],
                case["initial_state"]["bank_sha256"],
            ),
        ):
            if relpath not in file_sha:
                file_sha[relpath] = sha256_bytes((package / "files" / relpath).read_bytes())
            actual = file_sha[relpath]
            if actual != manifest.get(relpath) or actual != recorded:
                raise SystemExit(f"refused: a {kind} file's bytes disagree with MANIFEST.json or the roster")
            hashed[kind] = {"relpath": relpath, "sha256": actual}
        hashed["init"]["row"] = case["initial_state"]["row"]
        rows.append(
            {
                "schema": SCHEMA,
                "key": case["key"],
                "suite": case["suite"],
                "classification_id": case["classification"]["id"],
                "axis": case["axis"],
                "source": case["source"],
                "bddl": hashed["bddl"],
                "init": hashed["init"],
                "roster_row_sha256": sha256_bytes(canonical(case)),
                "table_row_sha256": sha256_bytes(canonical(entry)),
            }
        )
    rows.sort(key=lambda r: (r["key"], r["classification_id"]))
    if len({(r["key"], r["classification_id"]) for r in rows}) != len(rows):
        raise SystemExit("refused: (key, classification id) repeats")
    return rows


def gzip_bytes(rows: list[dict]) -> bytes:
    raw = b"".join(canonical(r) + b"\n" for r in rows)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
        g.write(raw)
    return buf.getvalue()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--package",
        type=Path,
        required=True,
        help="frozen package folder (freeze.py's output for draw v16b)",
    )
    ap.add_argument("--out", type=Path, required=True, help="output .jsonl.gz; must not exist")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refused: {args.out} exists (never overwritten)")
    rows = build_rows(args.package, FROZEN)
    data = gzip_bytes(rows)
    args.out.write_bytes(data)
    summary = {
        "schema": SCHEMA,
        "rows": len(rows),
        "distinct_files": len({r["bddl"]["relpath"] for r in rows} | {r["init"]["relpath"] for r in rows}),
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "package_pins": FROZEN,
    }
    json.dump(summary, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
