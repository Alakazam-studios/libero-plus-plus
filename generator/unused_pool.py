# ABOUTME: Audit of the LIBERO-Plus BDDL instances the authors shipped but no test case uses (the "pool").
# ABOUTME: Pins the pool per factor and suite, compares used and unused text features, checks language training overlap.
"""Read-only: parses BDDL/XML text and Python source; never instantiates MuJoCo or robosuite.

Run (rapidfuzz + numpy for the language near-match, defusedxml for the authors' XML):
    uv run --no-project --with rapidfuzz --with defusedxml --with numpy python unused_pool.py \
        --repo $LIBERO_PLUS_REPO --catalog $LPP_TEST_CATALOG --out $LPP_POOL_DIR \
        --assets-listing $LPP_POOL_DIR/assets_listing.json --train-text $LPP_POOL_DIR/lang_train \
        --authors-tasks $LPP_POOL_DIR/hf/tasks.jsonl

Writes into --out: pool.jsonl (one row per shipped BDDL, with the test case names it resolves), summary.json,
unused_stems.txt (the stems of the unused, non-copy BDDLs, sorted, one per line: build.py reads it), and xml/ (scene
XMLs read from the authors' assets.zip by HTTP range requests). pool.jsonl names test cases: keep --out out of git.
"""

import argparse
import ast
import collections
import concurrent.futures
import json
import math
import re
import statistics
import struct
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ASSETS_URL = (
    "https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip"
)
FACTOR_PATTERNS = (
    ("light", re.compile(r"_light_(\d+)$")),
    ("language", re.compile(r"_language_(\d+)$")),
    ("table", re.compile(r"_table_(\d+)$")),
    ("tb", re.compile(r"_tb_(\d+)$")),
    ("add", re.compile(r"_add_(\d+)$")),
    ("level", re.compile(r"_level(\d+)_sample(\d+)$")),
)
NEAR_RATIO = (
    0.2  # normalised Levenshtein distance (edit distance / longer length) at or below which two texts are "near"
)
MAX_CHARS_TRAIN_TEXT = 400  # longer strings in a training file are prose (docs, prompts), not instructions
HTTP_TOO_MANY_REQUESTS = 429
ZIP_DEFLATE = 8
MIN_WORDS_TRAIN_TEXT = 3  # a string from a training file counts as an instruction only with at least this many words


def factor_of(stem):
    for name, rx in FACTOR_PATTERNS:
        m = rx.search(stem)
        if m:
            base = stem[: m.start()]
            return name, base.removesuffix("_moved")  # libero_goal names its displacement files <task>_moved_levelK
    return "base", stem


def load_task_map(repo):
    src = (repo / "libero/libero/benchmark/libero_suite_task_map.py").read_text()
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            out.update(ast.literal_eval(node.value))
    return out


def resolve_case(name):
    """The repo's own rule (benchmark/__init__.py grab_language_from_filename): the BDDL is the name before `_view_`."""
    return name.split("_view_")[0] + ".bddl"


def sexpr_block(text, key):
    i = text.find("(" + key)
    if i < 0:
        return ""
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "("
        depth -= text[j] == ")"
        if depth == 0:
            return text[i : j + 1]
    return text[i:]


def parse_bddl(path):
    text = path.read_text()
    head = re.search(r"\(problem\s+([^\s)]+)", text)
    if head is None:
        raise ValueError(f"{path}: no (problem ...) header")
    problem = head.group(1)
    lang = re.search(r"\(:language\s+([^)]*)\)", text)
    objects = [
        (name, typ)
        for names, typ in re.findall(
            r"^\s*([^()\n]+?)\s+-\s+(\S+)\s*$",
            sexpr_block(text, ":objects"),
            re.MULTILINE,
        )
        for name in names.split()  # one line may declare several instances: "a_1 a_2 - type"
    ]
    regions = {}
    for m in re.finditer(r"\((\w+)\s*\(:target\s+\w+\)\s*\(:ranges\s*\(\s*\(([^)]*)\)", text):
        vals = [float(v) for v in m.group(2).split()]
        regions[m.group(1)] = ((vals[0] + vals[2]) / 2, (vals[1] + vals[3]) / 2)
    return {
        "problem": problem,
        "language": lang.group(1).strip() if lang else None,
        "objects": objects,
        "regions": regions,
    }


def load_problem_classes(repo):
    """Class name (lower case) -> scene_xml and scene_properties, read as text from envs/problems/*.py."""
    out = {}
    for f in sorted((repo / "libero/libero/envs/problems").glob("*.py")):
        src = f.read_text()
        heads = list(re.finditer(r"^class (\w+)\(", src, re.MULTILINE))
        for k, h in enumerate(heads):
            body = src[h.end() : heads[k + 1].start() if k + 1 < len(heads) else len(src)]
            xml = re.search(r'"scene_xml":\s*"([^"]+)"', body)
            floor = re.search(r'"floor_style":\s*"([^"]+)"', body)
            wall = re.search(r'"wall_style":\s*"([^"]+)"', body)
            out[h.group(1).lower()] = {
                "scene_xml": xml.group(1) if xml else None,
                "floor_style": floor.group(1) if floor else None,
                "wall_style": wall.group(1) if wall else None,
            }
    return out


def http_range(url, a, b, tries=10):
    """One byte range; backs off on HTTP 429 (the Hub rate-limits a burst of range reads)."""
    for k in range(tries):
        req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != HTTP_TOO_MANY_REQUESTS or k == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 0) or min(300, 2 ** (k + 3)))
    raise RuntimeError("unreachable")


def fetch_member(entry, dest):
    if dest.exists():
        return dest.read_bytes()
    # one range read: local header (30 bytes + name + extra, extra assumed under 1 KiB) plus the compressed data
    blob = http_range(
        ASSETS_URL,
        entry["off"],
        entry["off"] + 30 + len(entry["name"].encode()) + 1024 + entry["csz"],
    )
    fl, xl = struct.unpack("<HH", blob[26:30])
    data = blob[30 + fl + xl : 30 + fl + xl + entry["csz"]]
    data = zlib.decompress(data, -15) if entry["meth"] == ZIP_DEFLATE else data
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return data


def light_features(xml_bytes):
    root = ET.fromstring(xml_bytes)
    lights = root.findall(".//light")

    def mean3(s):
        return statistics.fmean(float(v) for v in s.split()) if s else 0.0

    feats = {
        "n_lights": len(lights),
        "diffuse_mean": statistics.fmean(mean3(lt.get("diffuse", "0.7 0.7 0.7")) for lt in lights) if lights else 0.0,
        "specular_mean": statistics.fmean(mean3(lt.get("specular", "0.3 0.3 0.3")) for lt in lights) if lights else 0.0,
        "ambient_mean": statistics.fmean(mean3(lt.get("ambient", "0 0 0")) for lt in lights) if lights else 0.0,
        "castshadow_share": statistics.fmean(lt.get("castshadow", "true") == "true" for lt in lights)
        if lights
        else 0.0,
        "directional_share": statistics.fmean(lt.get("directional", "false") == "true" for lt in lights)
        if lights
        else 0.0,
    }
    # colour cast: spread between the RGB channels of diffuse, averaged over lights (0 = white light)
    casts = []
    for lt in lights:
        rgb = [float(v) for v in lt.get("diffuse", "0.7 0.7 0.7").split()]
        casts.append(max(rgb) - min(rgb))
    feats["diffuse_colour_spread"] = statistics.fmean(casts) if casts else 0.0
    head = root.find(".//headlight")
    feats["headlight_diffuse"] = mean3(head.get("diffuse")) if head is not None and head.get("diffuse") else None
    return feats


def texture_files(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = {}
    for t in root.findall(".//texture"):
        if t.get("file") and t.get("name") in ("tex-table", "tex-wall", "texplane"):
            out[t.get("name")] = Path(t.get("file")).stem
    return out


def texture_family(name):
    m = re.match(r"[A-Za-z]+?(?=\d|_|$)", name)
    return m.group(0) if m else name


def norm_text(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def mann_whitney(a, b):
    """AUC = P(a > b) + 0.5 P(a == b), and a two-sided normal-approximation p (no tie correction)."""
    if not a or not b:
        return None
    pooled = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i = [0.0] * len(pooled), 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    ra = sum(r for r, (_, g) in zip(ranks, pooled, strict=True) if g == 0)
    n1, n2 = len(a), len(b)
    u = ra - n1 * (n1 + 1) / 2
    mu, sd = n1 * n2 / 2, math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (u - mu) / sd if sd else 0.0
    return {
        "auc_unused_gt_used": round(u / (n1 * n2), 4),
        "z": round(z, 2),
        "p_two_sided": float(f"{math.erfc(abs(z) / math.sqrt(2)):.3g}"),
    }


def describe(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    q = statistics.quantiles(vals, n=4) if len(vals) > 1 else [vals[0]] * 3
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "q1": round(q[0], 4),
        "median": round(q[1], 4),
        "q3": round(q[2], 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def compare(rows, key):
    unused = [r["feat"].get(key) for r in rows if not r["used"] and r["feat"].get(key) is not None]
    used = [r["feat"].get(key) for r in rows if r["used"] and r["feat"].get(key) is not None]
    return {
        "used": describe(used),
        "unused": describe(unused),
        "test": mann_whitney(unused, used),
    }


def collect_strings(obj, out):
    if isinstance(obj, str):
        if len(obj.split()) >= MIN_WORDS_TRAIN_TEXT and len(obj) <= MAX_CHARS_TRAIN_TEXT and "/" not in obj:
            out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not str(k).startswith("_"):
                collect_strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_strings(v, out)


def load_training_text(folder):
    by_file = {}
    for f in sorted(Path(folder).iterdir()):
        strings = set()
        if f.suffix == ".jsonl":
            for line in f.read_text().splitlines():
                if line.strip():
                    collect_strings(json.loads(line), strings)
        elif f.suffix == ".json":
            collect_strings(json.loads(f.read_text()), strings)
        by_file[f.name] = strings
    return by_file


def language_overlap(queries, corpus):
    """For each query text: exact (after norm_text) and nearest normalised Levenshtein distance against the corpus."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist

    q = [norm_text(s) for s in queries]
    c = sorted({norm_text(s) for s in corpus})
    cset = set(c)
    exact = [s in cset for s in q]
    dist = cdist(q, c, scorer=Levenshtein.normalized_distance, workers=2, dtype="float64")
    best = dist.min(axis=1) if len(c) else [1.0] * len(q)
    arg = dist.argmin(axis=1) if len(c) else [None] * len(q)
    return (
        exact,
        [float(b) for b in best],
        [c[a] if a is not None else None for a in arg],
    )


def resolve_test_cases(task_map):
    """Suite-relative BDDL path -> the test case names that open it."""
    resolved = collections.defaultdict(list)
    for suite in SUITES:
        for name in task_map[suite]:
            resolved[f"{suite}/{resolve_case(name)}"].append(name)
    return resolved


def shipped_rows(bddl_root, resolved):
    rows: list[dict[str, Any]] = []
    for suite in SUITES:
        for f in sorted((bddl_root / suite).glob("*.bddl")):
            stem = f.stem
            factor, base = factor_of(stem)
            rel = f"{suite}/{f.name}"
            rows.append(
                {
                    "suite": suite,
                    "file": f.name,
                    "factor": factor,
                    "base": base,
                    "copy_file": " copy" in stem,
                    "used": rel in resolved,
                    "cases": resolved.get(rel, []),
                    "feat": {},
                }
            )
    return rows


def unused_stems(rows):
    """build.py's pool: every shipped BDDL no test case resolves to, editor copies (" copy" in the stem) left out."""
    return "".join(f"{s}\n" for s in sorted(Path(r["file"]).stem for r in rows if not r["used"] and not r["copy_file"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assets-listing", type=Path, required=True)
    ap.add_argument("--train-text", type=Path, required=True)
    ap.add_argument("--authors-tasks", type=Path, required=True)
    args = ap.parse_args()
    lib = args.repo / "libero/libero"
    bddl_root = lib / "bddl_files"
    summary: dict[str, Any] = {}

    # 1. The test cases, resolved by the repo's own rule; cross-checked with the catalog's relpath.
    task_map = load_task_map(args.repo)
    resolved = resolve_test_cases(task_map)
    catalog = [json.loads(line) for line in args.catalog.read_text().splitlines()]
    cat_paths = {r["bddl"]["relpath"].removeprefix("bddl_files/") for r in catalog}
    level_of = {r["key"]: r["difficulty"] for r in catalog}
    missing = sorted(p for p in resolved if not (bddl_root / p).exists())
    summary["test"] = {
        "cases_in_task_map": sum(len(task_map[s]) for s in SUITES),
        "distinct_bddls_resolved": len(resolved),
        "catalog_relpaths_equal_resolver": cat_paths == set(resolved),
        "resolved_paths_missing_on_disk": len(missing),
    }

    # 2. Every shipped BDDL in the four suite folders, marked used or unused.
    rows = shipped_rows(bddl_root, resolved)
    pool = collections.Counter((r["factor"], r["suite"], r["used"]) for r in rows if not r["copy_file"])
    table = {}
    for factor in ("light", "table", "tb", "add", "level", "language", "base"):
        table[factor] = {
            s: {
                "shipped": pool[(factor, s, True)] + pool[(factor, s, False)],
                "used": pool[(factor, s, True)],
                "unused": pool[(factor, s, False)],
            }
            for s in SUITES
        }
        table[factor]["all"] = {k: sum(table[factor][s][k] for s in SUITES) for k in ("shipped", "used", "unused")}
    summary["pool"] = table
    summary["pool_total_unused"] = sum(table[f]["all"]["unused"] for f in table)
    summary["copy_files"] = sum(r["copy_file"] for r in rows)

    # 3. Why the two earlier counts differ: a basename join over every bddl_files folder (libero_mix duplicates them).
    all_files = [p for p in bddl_root.glob("*/*.bddl")]
    cat_basenames = {Path(p).name for p in cat_paths}
    by_folder = collections.Counter(
        p.parent.name for p in all_files if p.name not in cat_basenames and " copy" not in p.name
    )
    mix = {p.name: p for p in (bddl_root / "libero_mix").glob("*.bddl")}
    identical = sum(
        1
        for r in rows
        if r["file"] in mix and (bddl_root / r["suite"] / r["file"]).read_bytes() == mix[r["file"]].read_bytes()
    )
    summary["count_reconciliation"] = {
        "basename_join_unmatched_by_folder": dict(by_folder),
        "basename_join_unmatched_total": sum(by_folder.values()),
        "libero_mix_files": len(mix),
        "suite_files_with_byte_identical_libero_mix_copy": identical,
    }

    # 4. Features from text.
    parsed = {}
    for r in rows:
        parsed[(r["suite"], r["file"])] = parse_bddl(bddl_root / r["suite"] / r["file"])
    base_parsed = {}
    for r in rows:
        if r["factor"] == "base" and not r["copy_file"]:
            base_parsed[(r["suite"], r["base"])] = parsed[(r["suite"], r["file"])]
    classes = load_problem_classes(args.repo)
    listing = {
        e["name"].split("/assets/", 1)[1]: e
        for e in json.loads(args.assets_listing.read_text())
        if "/assets/" in e["name"]
    }

    xml_needed = {}
    for r in rows:
        p = parsed[(r["suite"], r["file"])]
        cls = classes.get(p["problem"].lower(), {})
        r["feat"]["problem"] = p["problem"]
        r["feat"]["scene_xml"] = cls.get("scene_xml")
        r["feat"]["floor_style"] = cls.get("floor_style")
        r["feat"]["wall_style"] = cls.get("wall_style")
        if r["factor"] in ("light", "table", "tb") and cls.get("scene_xml"):
            xml_needed[cls["scene_xml"]] = listing.get(cls["scene_xml"])
    absent = sorted(k for k, v in xml_needed.items() if v is None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {k: ex.submit(fetch_member, v, args.out / "xml" / k) for k, v in xml_needed.items() if v is not None}
        xml_bytes = {k: f.result() for k, f in futs.items()}
    summary["scene_xml"] = {
        "needed": len(xml_needed),
        "fetched": len(xml_bytes),
        "absent_from_assets_zip": absent,
    }

    for r in rows:
        p = parsed[(r["suite"], r["file"])]
        b = base_parsed.get((r["suite"], r["base"]))
        x = xml_bytes.get(r["feat"]["scene_xml"])
        if r["factor"] == "light" and x:
            r["feat"].update(light_features(x))
        if r["factor"] in ("table", "tb"):
            # libero_object's floor scenes carry the texture as floor_style (no scene_xml); the others in tex-table.
            tex = texture_files(x) if x else {}
            surface = tex.get("tex-table") or r["feat"]["floor_style"]
            bg = re.search(r"_bg_(.+)\.xml$", r["feat"]["scene_xml"] or "")
            r["feat"]["surface_texture"] = surface
            r["feat"]["background"] = bg.group(1) if bg else r["feat"]["wall_style"]
            r["feat"]["surface_background"] = f"{surface}|{r['feat']['background']}"
            r["feat"]["surface_family"] = texture_family(surface or "")
        if r["factor"] in ("add", "level") and b:
            base_objs = {o for o, _ in b["objects"]}
            added = [t for o, t in p["objects"] if o not in base_objs]
            r["feat"]["n_added"] = len(added)
            r["feat"]["added_types"] = sorted(added)
            shifts = [math.dist(c, b["regions"][k]) for k, c in p["regions"].items() if k in b["regions"]]
            r["feat"]["max_region_shift_m"] = max(shifts) if shifts else 0.0
            r["feat"]["mean_region_shift_m"] = statistics.fmean(shifts) if shifts else 0.0
        if r["factor"] == "level":
            r["feat"]["file_level"] = int(re.findall(r"_level(\d+)_", r["file"])[0])
        if r["factor"] == "language" and b:
            from rapidfuzz.distance import Levenshtein

            t, t0 = norm_text(p["language"]), norm_text(b["language"])
            r["feat"]["text"] = p["language"]
            r["feat"]["words"] = len(t.split())
            r["feat"]["chars"] = len(t)
            r["feat"]["lev_to_base"] = Levenshtein.normalized_distance(t, t0)
            w, w0 = set(t.split()), set(t0.split())
            r["feat"]["base_word_recall"] = len(w & w0) / len(w0)
        if r["used"]:
            r["feat"]["test_levels"] = sorted(
                {level_of[k] for c in r["cases"] if (k := f"{r['suite']}/{c}") in level_of} - {None}
            )

    feats = {}
    for factor, keys in (
        (
            "light",
            (
                "diffuse_mean",
                "specular_mean",
                "ambient_mean",
                "castshadow_share",
                "directional_share",
                "diffuse_colour_spread",
                "n_lights",
            ),
        ),
        ("add", ("n_added", "max_region_shift_m")),
        ("level", ("max_region_shift_m", "mean_region_shift_m", "file_level")),
        ("language", ("words", "chars", "lev_to_base", "base_word_recall")),
    ):
        fr = [r for r in rows if r["factor"] == factor]
        feats[factor] = {k: compare(fr, k) for k in keys}
    # categorical: level number for displacement files, added object types, texture families, styles.
    lev = collections.Counter((r["feat"]["file_level"], r["used"]) for r in rows if r["factor"] == "level")
    feats["level"]["by_file_level"] = {lv: {"used": lev[(lv, True)], "unused": lev[(lv, False)]} for lv in range(1, 6)}
    nadd = collections.Counter((r["feat"]["n_added"], r["used"]) for r in rows if r["factor"] == "add")
    feats["add"]["by_n_added"] = {
        n: {"used": nadd[(n, True)], "unused": nadd[(n, False)]} for n in sorted({k for k, _ in nadd})
    }

    def only_unused(factor_set, key):
        used_vals, unused_vals = set(), set()
        for r in rows:
            if r["factor"] in factor_set:
                vals = r["feat"].get(key)
                vals = vals if isinstance(vals, list) else [vals]
                (used_vals if r["used"] else unused_vals).update(v for v in vals if v is not None)
        return {
            "distinct_used": len(used_vals),
            "distinct_unused": len(unused_vals),
            "only_in_unused": sorted(unused_vals - used_vals),
        }

    feats["table"] = {}
    feats["light"]["scene_xml_sets"] = only_unused({"light"}, "scene_xml")
    feats["table"]["surface_texture_sets"] = only_unused({"table", "tb"}, "surface_texture")
    feats["table"]["background_sets"] = only_unused({"table", "tb"}, "background")
    feats["table"]["surface_background_sets"] = only_unused({"table", "tb"}, "surface_background")
    feats["table"]["family_sets"] = only_unused({"table", "tb"}, "surface_family")
    feats["add"]["added_type_sets"] = only_unused({"add"}, "added_types")
    fam = collections.Counter(
        (r["feat"].get("surface_family"), r["used"]) for r in rows if r["factor"] in ("table", "tb")
    )
    feats["table"]["by_family"] = {
        f: {"used": fam[(f, True)], "unused": fam[(f, False)]}
        for f in sorted({k for k, _ in fam}, key=lambda z: (-(fam[(z, True)] + fam[(z, False)]), str(z)))
    }
    # retention per base task: how many of each task's shipped instances made it into test
    ret = {}
    for factor in ("light", "table", "tb", "add", "level", "language"):
        per = collections.Counter((r["suite"], r["base"], r["used"]) for r in rows if r["factor"] == factor)
        shares = []
        for s, b in sorted({(s, b) for s, b, _ in per}):
            tot = per[(s, b, True)] + per[(s, b, False)]
            shares.append(per[(s, b, True)] / tot)
        ret[factor] = describe(shares)
    feats["retention_share_per_base_task"] = ret
    # test level mix per factor (catalog difficulty, 1..5)
    lvl = collections.Counter()
    for r in catalog:
        lvl[(r["axis"], r["difficulty"])] += 1
    summary["test_level_mix"] = {
        a: {lv: lvl[(a, lv)] for lv in (1, 2, 3, 4, 5, None) if lvl[(a, lv)]} for a in sorted({a for a, _ in lvl})
    }
    summary["features"] = feats

    # 5. Language overlap: unused rewordings against the authors' training prompts, the --train-text files, and test.
    lang_rows = [r for r in rows if r["factor"] == "language"]
    unused_lang = [r for r in lang_rows if not r["used"]]
    used_text = [r["feat"]["text"] for r in lang_rows if r["used"]]
    authors = [json.loads(line)["task"] for line in args.authors_tasks.read_text().splitlines() if line.strip()]
    train = load_training_text(args.train_text)
    corpora = {
        "authors_lerobot_tasks": set(authors),
        **train,
        "test_language_rewordings_used": set(used_text),
    }
    q = [r["feat"]["text"] for r in unused_lang]
    lang_overlap = {}
    for name, corpus in corpora.items():
        exact, best, nearest = language_overlap(q, corpus)
        near = [b <= NEAR_RATIO for b in best]
        lang_overlap[name] = {
            "corpus_strings": len(corpus),
            "unused_exact": sum(exact),
            "unused_near_le_0.2": sum(near),
            "nearest_distance": describe(best),
        }
        for r, e, bb, nn in zip(unused_lang, exact, best, nearest, strict=True):
            r["feat"].setdefault("overlap", {})[name] = {
                "exact": e,
                "dist": round(bb, 4),
                "nearest": nn,
            }
    # duplicates inside the unused pool and against the base instruction
    norm_unused = collections.Counter(norm_text(t) for t in q)
    lang_overlap["unused_duplicate_texts"] = sum(v - 1 for v in norm_unused.values() if v > 1)
    lang_overlap["unused_equal_to_base_instruction"] = sum(r["feat"]["lev_to_base"] == 0 for r in unused_lang)
    summary["language_overlap"] = lang_overlap

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "pool.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (args.out / "unused_stems.txt").write_text(unused_stems(rows))
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "test",
                    "pool_total_unused",
                    "count_reconciliation",
                    "scene_xml",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
