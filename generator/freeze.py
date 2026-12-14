# ABOUTME: Stages the freeze package of a LIBERO-Plus-Plus draw for scoring: the roster projected on the LIBERO-Plus
# ABOUTME: test roster's fields + source, the task table, the files tree, the manifest, the licence state and checks.
"""Reads a finished draw (finalize.py's output) and writes a NEW folder; never uploads, never deletes.

Writes the package an evaluation harness reads: cases.jsonl.gz (the scorer's fields only), table.jsonl.gz (one row per case: suite, task_id = the case's classification
id, name = case_name, language = instruction.as_shipped), MANIFEST.json ({"files": relpath -> sha256 of files/}),
files/ (bddl_files/, init_files/, LICENCE-STATE.json), LICENCE-STATE.json beside them; and, for the builder: provenance.jsonl.gz
(per key: the fields dropped from the row and the draw's own name), freeze-checks.json, freeze-summary.json. Gzip mtime
is 0, so a rebuild gives the same bytes.

Naming: a harness maps a plain name to an axis by its suffix (_table/_tb, _light, _add/_level) and reads a language
case only as a virtual name whose base is `<stem>_language_<n>` (the LIBERO-Plus roster's form). So a
language case `<stem>_language_<n>` is named `<stem>_language_<n>_view_0_0_100_0_0_initstate_0` in the package: same
BDDL file (LIBERO-Plus opens `<base>.bddl`), same init, the default view and robot. provenance.jsonl.gz keeps the draw's
name.

`--schema FILE.jsonl.gz` prints a roster's key paths and value types only (no value), so a roster this builder may not
read (the LIBERO-Plus test roster) can be compared by its owner: `--reference-schema` then checks ours against that
printout.

Run: uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml --with rapidfuzz
  --with pulp==2.9.0 python freeze.py --draw <draw dir> --out <new dir>"""

import argparse
import collections
import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build

# the LIBERO-Plus test roster's fields (cases.jsonl.gz of the scoring harness, sha256 dc9fc8e5), then ours
FIELDS = (
    "key",
    "suite",
    "case_name",
    "task",
    "axis",
    "difficulty",
    "bddl",
    "initial_state",
    "harness",
    "instruction",
    "task_instruction",
    "task_instruction_bddl",
    "classification",
    "training_relation",
    "source",
)
AXES = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
)
VIRTUAL = ("Camera Viewpoints", "Robot Initial States", "Sensor Noise", "Language Instructions")  # virtual names
LANGUAGE_VIRTUAL = "_view_0_0_100_0_0_initstate_0"  # the default view and robot start of a language case's name
VIEW_RX = re.compile(r"_view_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_initstate_(\d+)(?:_noise_(\d+))?$")
NOISE_LEVELS = range(1, 51)  # above 50 the wrapper silently gives no noise
ROBOT_CLASSES = range(1, 501)  # the shipped MountedPanda1-500
# the schema comparison with the LIBERO-Plus test roster: the differences, declared
DECLARED = {
    "source": "an extra field (requested by the scorer)",
    "instruction.encoded_suffix, instruction.suffix_after_training_instruction": "always str here; the pinned roster "
    "allows None or str (a subset)",
    "difficulty": "always null here; the pinned roster has int or str. Test's level is a model outcome, the new-set "
    "wrapper refuses difficulty_level filters, and no scoring code reads it",
}
LICENCE = {
    "object": "LIBERO-Plus-Plus: roster, task table, BDDL files and initial states",
    "components": [
        {
            "name": "LIBERO-Plus (base BDDLs and init files, the authors' unused variant files, assets and problem "
            "classes the new BDDLs name)",
            "upstream": "https://github.com/sylvestf/LIBERO-plus",
            "pin": "4976dc30028e805ff8094b55501d532c48fec182; assets Sylvest/LIBERO-plus@dd2bd61b",
            "licence": "none found in the pinned repo (no LICENSE file); the upstream repo's licence as published",
        },
        {
            "name": "new BDDLs (layout, light, background, language variants) and the roster, made by build.py",
            "upstream": "the LIBERO-Plus-Plus repository, generator/",
            "pin": "the commit that built the draw",
            "licence": "none found (derived from LIBERO-Plus files)",
        },
        {
            "name": "initial states of the extended layout cases (simulator states from the layout preflights)",
            "upstream": "robosuite 1.4.0 and mujoco 3.2.3 on LIBERO-Plus",
            "pin": "robosuite==1.4.0, mujoco==3.2.3",
            "licence": "none found for the derived states; MIT (robosuite), Apache-2.0 (mujoco)",
        },
        {
            "name": "writer instructions (language cases)",
            "upstream": "DeepSeek through OpenRouter (writer template v8)",
            "pin": "template sha256 08f233d0dae3dbbb3cbfd90cf6184a479b34a7bc74c54eb9646e4f3843a4978a",
            "licence": "none found (model outputs under the provider's terms)",
        },
    ],
    "status": "derived from LIBERO-Plus files with no licence found: do not redistribute",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schema(rows):
    """key path -> sorted value type names, over every row (nested dicts as a.b; lists by their element types)."""
    out = collections.defaultdict(set)

    def walk(v, path):
        if isinstance(v, dict):
            out[path].add("dict")
            for k, x in v.items():
                walk(x, f"{path}.{k}" if path else k)
        elif isinstance(v, list):
            out[path].add("list")
            for x in v:
                walk(x, f"{path}[]")
        else:
            out[path].add(type(v).__name__)

    for r in rows:
        walk(r, "")
    return {k: sorted(v) for k, v in sorted(out.items()) if k}


def project(row):
    """(scorer row, provenance row): the pinned fields + source, in that order, a language case under its virtual
    name; the rest kept apart by key, with the draw's own key."""
    missing = [f for f in FIELDS if f not in row]
    if missing:
        raise ValueError(f"{row.get('key')}: missing {missing}")
    out = {f: row[f] for f in FIELDS}
    if row["axis"] == "Language Instructions" and not VIEW_RX.search(row["case_name"]):
        out["case_name"] = row["case_name"] + LANGUAGE_VIRTUAL
        out["key"] = f"{row['suite']}/{out['case_name']}"
    rest = {k: v for k, v in row.items() if k not in FIELDS}
    return out, {"key": out["key"], "draw_key": row["key"], **rest}


def table_of(rows):
    """One table row per case, in roster order: the case's classification id is its fixed task_id."""
    return [
        {
            "suite": r["suite"],
            "task_id": r["classification"]["id"],
            "name": r["case_name"],
            "language": r["instruction"]["as_shipped"],
        }
        for r in rows
    ]


def checks(rows, tree, classes):
    """name -> count of rows breaking it (0 is a pass), and counts worth reporting."""
    bad = collections.Counter()
    seen = collections.Counter()
    keys = [r["key"] for r in rows]
    ids = [r["classification"]["id"] for r in rows]
    bad["duplicate key"] = len(keys) - len(set(keys))
    bad["duplicate classification id"] = len(ids) - len(set(ids))
    for r in rows:
        seen[f"axis {r['axis']}"] += 1
        bad["field set differs"] += tuple(r) != FIELDS
        bad["axis not one of the seven"] += r["axis"] not in AXES
        b = tree / r["bddl"]["relpath"]
        bad["bddl missing"] += not b.exists()
        bad["bddl sha differs"] += b.exists() and sha256(b) != r["bddl"]["sha256"]
        ini = r["initial_state"]
        i = tree / ini["bank_relpath"]
        bad["init missing"] += not i.exists()
        bad["init sha null"] += ini["bank_sha256"] is None
        bad["init sha differs"] += i.exists() and ini["bank_sha256"] is not None and sha256(i) != ini["bank_sha256"]
        if b.exists():
            m = re.search(r"\(problem\s+([^\s)]+)\)", b.read_text())
            bad["problem class not shipped"] += m is None or m.group(1).lower() not in classes
        name_view = VIEW_RX.search(r["case_name"])
        if r["axis"] in VIRTUAL:
            stem = r["case_name"][: name_view.start()] if name_view else r["case_name"]
            base = f"bddl_files/{r['suite']}/{stem}.bddl"
            bad["virtual name not parsed (camera whole numbers)"] += name_view is None
            bad["virtual case not on its base BDDL"] += r["bddl"]["relpath"] != base
            own = stem == r["task"].split("/", 1)[1]
            bad["parametric case off its task's BDDL"] += r["axis"] != "Language Instructions" and not own
            bad["base BDDL not beside its variants"] += not (tree / base).exists()
            if name_view and name_view.group(7) is not None:
                seen["noise level"] += 1
                bad["noise level outside 1-50"] += int(name_view.group(7)) not in NOISE_LEVELS
            bad["noise axis without a noise level"] += r["axis"] == "Sensor Noise" and not (
                name_view and name_view.group(7)
            )
        rv, ri = ini["robot_variant"], ini["robot_variant_index"]
        if r["axis"] == "Robot Initial States":
            n = re.fullmatch(r"MountedPanda(\d+)", rv or "")
            bad["robot start outside MountedPanda1-500"] += n is None or int(n.group(1)) not in ROBOT_CLASSES
            bad["robot index differs from its class"] += n is None or int(n.group(1)) != ri
            bad["robot name initstate differs from its class"] += not name_view or int(name_view.group(6)) != ri
        else:
            bad["non-robot case with a robot variant"] += rv is not None or ri != 0
    return dict(bad), dict(seen)


def write_gz(path, rows):
    with gzip.GzipFile(path, "wb", mtime=0) as f:  # mtime 0: same bytes on every rebuild
        f.write("".join(json.dumps(r) + "\n" for r in rows).encode())


def freeze(draw, out):
    if out.exists():
        raise FileExistsError(out)
    rows = [json.loads(x) for x in (draw / "cases.jsonl").read_text().splitlines()]
    scorer, prov = zip(*(project(r) for r in rows), strict=True)
    scorer = list(scorer)
    table = table_of(scorer)
    tree = out / "files"
    for sub in ("bddl_files", "init_files"):
        shutil.copytree(draw / sub, tree / sub)
    write_gz(out / "cases.jsonl.gz", scorer)
    write_gz(out / "table.jsonl.gz", table)
    write_gz(out / "provenance.jsonl.gz", prov)
    files = {
        str(p.relative_to(tree)): sha256(p)
        for sub in ("bddl_files", "init_files")
        for p in sorted((tree / sub).rglob("*"))
        if p.is_file()
    }
    (out / "MANIFEST.json").write_text(json.dumps({"files": files}, indent=1) + "\n")
    for d in (out, tree):
        (d / "LICENCE-STATE.json").write_text(json.dumps(LICENCE, indent=1) + "\n")
    bad, seen = checks(scorer, tree, build.load_classes_lower())
    ids = collections.Counter((t["suite"], t["task_id"]) for t in table)
    keys = {r["key"] for r in scorer}
    bad["table: (suite, task_id) repeated"] = sum(n - 1 for n in ids.values())
    bad["table: fields differ"] = sum(tuple(t) != ("suite", "task_id", "name", "language") for t in table)
    bad["table: task_id not an integer"] = sum(type(t["task_id"]) is not int for t in table)
    bad["table: name is not a roster key"] = sum(f"{t['suite']}/{t['name']}" not in keys for t in table)
    bad["roster case without a table row"] = len(keys - {f"{t['suite']}/{t['name']}" for t in table})
    listed = {r["bddl"]["relpath"] for r in scorer} | {r["initial_state"]["bank_relpath"] for r in scorer}
    seen["files in the tree"] = len(files)
    seen["files the roster names"] = len(listed)
    seen["tree files no row names"] = len(set(files) - listed)
    seen["language cases renamed to their virtual name"] = sum(1 for p in prov if p["key"] != p["draw_key"])
    (out / "freeze-checks.json").write_text(json.dumps({"failures": bad, "counts": seen}, indent=1) + "\n")
    summary = {
        "draw": str(draw),
        "cases": len(scorer),
        "files": len(files),
        "checks_pass": not any(bad.values()),
        "sha256": {n: sha256(out / n) for n in ("cases.jsonl.gz", "table.jsonl.gz", "MANIFEST.json")},
        "draw_cases_jsonl_sha256": sha256(draw / "cases.jsonl"),
        "declared_differences_from_the_pinned_roster": DECLARED,
    }
    (out / "freeze-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary, bad, seen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw", type=Path, help="the finished draw (cases.jsonl, tasks.json, bddl_files, init_files)")
    ap.add_argument("--out", type=Path, help="the new freeze folder (must not exist)")
    ap.add_argument("--schema", type=Path, help="print a roster .jsonl.gz's key paths and types only, and stop")
    ap.add_argument("--reference-schema", type=Path, help="with --out done: compare its roster to this --schema output")
    args = ap.parse_args(argv)
    if args.schema:
        with gzip.open(args.schema, "rt") as f:
            print(json.dumps(schema(json.loads(x) for x in f), indent=1))
        return 0
    if args.reference_schema:
        with gzip.open(args.out / "cases.jsonl.gz", "rt") as f:
            ours = schema(json.loads(x) for x in f)
        ref = json.loads(args.reference_schema.read_text())
        diff = {k: {"ours": ours.get(k), "reference": ref.get(k)} for k in sorted(set(ours) | set(ref))}
        diff = {k: v for k, v in diff.items() if v["ours"] != v["reference"]}
        print(json.dumps({"same_schema": not diff, "differences": diff}, indent=1))
        return 0 if not diff else 1
    summary, bad, seen = freeze(args.draw, args.out)
    print(json.dumps({"summary": summary, "failures": bad, "counts": seen}, indent=1))
    return 0 if summary["checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
