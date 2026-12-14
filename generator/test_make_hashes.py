# ABOUTME: Tests of make_hashes.py on a two-case fake package: same bytes twice, and refusals on a wrong pin,
# ABOUTME: a file whose bytes disagree with MANIFEST.json, and an existing output.
import gzip
import hashlib
import json

import make_hashes as mh
import pytest


def write_gz(path, rows):
    with gzip.GzipFile(filename="", mode="wb", fileobj=open(path, "wb"), mtime=0) as g:
        g.write(b"".join(json.dumps(r).encode() + b"\n" for r in rows))


@pytest.fixture
def package(tmp_path):
    pkg = tmp_path / "pkg"
    files = {
        "bddl_files/s/a.bddl": b"bddl a",
        "bddl_files/s/b.bddl": b"bddl b",
        "init_files/s/t.pruned_init": b"init",
    }
    for rel, data in files.items():
        (pkg / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        (pkg / "files" / rel).write_bytes(data)
    sha = {rel: hashlib.sha256(d).hexdigest() for rel, d in files.items()}
    cases, table = [], []
    for i, name in enumerate(("b", "a")):
        bddl = f"bddl_files/s/{name}.bddl"
        cases.append(
            {
                "key": f"s/{name}",
                "suite": "s",
                "case_name": name,
                "axis": "Camera Viewpoints",
                "source": "parametric",
                "classification": {"id": i},
                "bddl": {"relpath": bddl, "sha256": sha[bddl]},
                "initial_state": {
                    "bank_relpath": "init_files/s/t.pruned_init",
                    "bank_sha256": sha["init_files/s/t.pruned_init"],
                    "row": i,
                },
            }
        )
        table.append({"suite": "s", "task_id": i, "name": name, "language": "x"})
    write_gz(pkg / "cases.jsonl.gz", cases)
    write_gz(pkg / "table.jsonl.gz", table)
    (pkg / "MANIFEST.json").write_text(json.dumps({"files": sha}))
    return pkg


def pins(pkg):
    return {
        n: hashlib.sha256((pkg / n).read_bytes()).hexdigest()
        for n in ("cases.jsonl.gz", "table.jsonl.gz", "MANIFEST.json")
    }


def test_same_bytes_twice_and_sorted(package):
    one = mh.gzip_bytes(mh.build_rows(package, pins(package)))
    two = mh.gzip_bytes(mh.build_rows(package, pins(package)))
    assert one == two
    rows = [json.loads(line) for line in gzip.decompress(one).splitlines()]
    assert [r["key"] for r in rows] == ["s/a", "s/b"]
    assert rows[0]["init"]["row"] == 1


def test_refuses_wrong_pin(package):
    bad = pins(package) | {"cases.jsonl.gz": "0" * 64}
    with pytest.raises(SystemExit, match="frozen"):
        mh.build_rows(package, bad)


def test_refuses_changed_file(package):
    p = pins(package)
    (package / "files/bddl_files/s/a.bddl").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="disagree"):
        mh.build_rows(package, p)


def test_refuses_existing_out(package, tmp_path, monkeypatch):
    out = tmp_path / "out.jsonl.gz"
    out.write_bytes(b"")
    with pytest.raises(SystemExit, match="exists"):
        mh.main(["--package", str(package), "--out", str(out)])
