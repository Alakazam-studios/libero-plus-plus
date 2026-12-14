# ABOUTME: Checks local case files against cases-hashes.jsonl.gz: per case, its BDDL and init file must exist under
# ABOUTME: one of the given roots with the published sha256. Reports per source; never writes a case file.
"""Roots are searched in order for each relpath (bddl_files/..., init_files/...):

    python verify_hashes.py --roots $LIBERO_PLUS_REPO/libero/libero [<package>/files ...]

An upstream LIBERO-Plus checkout alone holds every file of the parametric and unused-file ("pool") cases. The operator
("extended") and new-text ("writer") cases name new BDDL files, and the extended layout cases new init files: those
verify only against a package that holds them. Exit 0 when every case verifies, 1 otherwise. Prints counts only.
"""

import argparse
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "libero-plus-plus-case-hashes/v1"
PUBLISHED_SHA256 = "8dfed229d4c04116724fb0c8d72ed6818e093280aee7bc15e87cad88c965637c"


def file_state(roots, relpath, want, memo):
    """'same', 'differs' or 'missing': the first root holding relpath decides."""
    if relpath not in memo:
        path = next((r / relpath for r in roots if (r / relpath).is_file()), None)
        if path is None:
            memo[relpath] = "missing"
        else:
            memo[relpath] = "same" if hashlib.sha256(path.read_bytes()).hexdigest() == want else "differs"
    return memo[relpath]


def verify(table, roots):
    """source -> Counter of case verdicts ('verified', or the first failing file's kind and state)."""
    data = table.read_bytes()
    if hashlib.sha256(data).hexdigest() != PUBLISHED_SHA256:
        raise SystemExit(f"refused: {table} is not the published hash table ({PUBLISHED_SHA256[:8]})")
    by_source = collections.defaultdict(collections.Counter)
    memo = {}
    for line in gzip.decompress(data).decode().splitlines():
        row = json.loads(line)
        assert row["schema"] == SCHEMA, row["schema"]
        verdict = "verified"
        for kind in ("bddl", "init"):
            state = file_state(roots, row[kind]["relpath"], row[kind]["sha256"], memo)
            if state != "same":
                verdict = f"{kind} {state}"
                break
        by_source[row["source"]][verdict] += 1
    return {s: dict(c) for s, c in sorted(by_source.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=HERE / "cases-hashes.jsonl.gz")
    ap.add_argument("--roots", type=Path, nargs="+", required=True, help="folders holding bddl_files/ and init_files/")
    args = ap.parse_args(argv)
    report = verify(args.table, args.roots)
    total = sum(sum(c.values()) for c in report.values())
    verified = sum(c.get("verified", 0) for c in report.values())
    print(json.dumps({"cases": total, "verified": verified, "by_source": report}, indent=1))
    return 0 if verified == total else 1


if __name__ == "__main__":
    sys.exit(main())
