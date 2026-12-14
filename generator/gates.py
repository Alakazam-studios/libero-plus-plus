# ABOUTME: Matching gates of LIBERO-Plus-Plus: per-factor magnitudes from case files,
# ABOUTME: test's aggregate reference (bins, shares, quotas, TV null bounds), the gate check, and the rank subset.
"""Read-only on case files (BDDL, scene XML and Python text); never starts MuJoCo or robosuite. No outcome is read.

Subcommands (run with: uv run --no-project --with numpy --with defusedxml --with rapidfuzz python gates.py ...):

  reference --repo R --catalog C --xml-root D [--xml-root D2 ...] --out gates-reference.json [--records-out F]
      Computes every test case's magnitudes, the bin edges, test's shares, quotas for a set of --n cases and the TV
      null bounds. The json holds aggregates only (no case name, no case id). --records-out (per-case, names test
      cases) must be a path outside git.
  check --set S.jsonl --reference gates-reference.json --repo R --catalog C --xml-root D ... [--out verdict.json]
      Gates a built set. Exit 0 = PASS, 1 = REFUSED (every failed gate listed in the verdict).
  pool --repo R --xml-root D ... --reference gates-reference.json --pool-jsonl POOL --out F [--clean-stems-out S]
      What the authors' unused files can fill per gated bin (pool.jsonl from unused_pool.py; it names test cases, so
      it stays outside git; the output is aggregate). --clean-stems-out writes the "<suite>/<stem>" list of the unused
      rewordings clear of every training file and every test rewording (language.py reads it as test-clean-stems.json).
  rank-subset --set FROZEN.jsonl --manifest-sha256 H --out subset.json
      The frozen 2,000-case rank-check subset (rule R6), drawn after the freeze.

A set row (JSONL): case_id, axis (a catalog axis name), suite, task ("<suite>/<base task stem>"), source
(pool | extended | parametric | writer), case_name (camera, robot and noise carry the `_view_..._initstate_N[_noise_n]`
suffix as in test), bddl (path, absolute or relative to --bddl-root), and optional scene_xml (absolute path of the scene
XML when it is not one of the authors' shipped files), and optional init_row (row of the base task's init file the
episode starts from; default 0, which every test case uses).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unused_pool as up

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
AXES = {  # catalog axis name -> short factor key
    "Camera Viewpoints": "camera",
    "Robot Initial States": "robot",
    "Language Instructions": "language",
    "Light Conditions": "light",
    "Background Textures": "background",
    "Sensor Noise": "noise",
    "Objects Layout": "layout",
}
SOURCES = {  # which build sources each factor may use (rules R2-R5)
    "camera": {"parametric"},
    "robot": {"parametric"},
    "noise": {"parametric"},
    "light": {"pool", "extended"},
    "background": {"pool", "extended"},
    "layout": {"pool", "extended"},
    "language": {"pool", "writer"},
}
SET_SIZE = 10_000
NULL_DRAWS = 500
NULL_SEED = 20261107
NULL_PERCENTILE = 95
RANK_SUBSET = 2_000
RANK_SALT = "libero-plus-heldout-rank-v1"
QUANTILES = (0.2, 0.4, 0.6, 0.8)  # quintile edges
ZERO_SHARE_MIN = 0.05  # a magnitude whose test mass at exactly 0 reaches this share gets its own zero bin
DISCRETE_MAX = 5  # at most this many distinct test values: one bin per value
TOL = 1e-9
QUOTA_GATED = ("suite", "task", "factor")  # gated by exact cell quotas; their TV bound is that rounding
NOISE_TYPES = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")  # env_wrapper.py:288-306
NOISE_BAND = 10

# Camera: numpy copy of the LIBERO-Plus agentview transform (checked against camera poses stored by the simulator):
# V about -y around the pivot, H about z, S from the pivot, R about z, E about y.
PIVOT = np.array([0.0, 0.0, 0.8])
DECIMALS = 4
BASE_CAMERAS = {
    "libero_tabletop_manipulation": (
        (0.6586131746834771, 0.0, 1.6103500240372423),
        (0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349),
    ),
    "libero_kitchen_tabletop_manipulation": (
        (0.6586131746834771, 0.0, 1.6103500240372423),
        (0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349),
    ),
    "libero_study_tabletop_manipulation": (
        (0.4586131746834771, 0.0, 1.6103500240372423),
        (0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349),
    ),
    "libero_living_room_tabletop_manipulation": (
        (0.6065773716836134, 0.0, 0.96),
        (0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979),
    ),
    "libero_floor_manipulation": (
        (0.8965773716836134, 5.216182733499864e-07, 0.65),
        (0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979),
    ),
}
NOMINAL_VIEW = (0, 0, 100, 0, 0)
VIEW = re.compile(r"_view_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_initstate_(\d+)(?:_noise_(\d+))?$")
ROBOT_CLASS = re.compile(r"class MountedPanda(\d+)\(MountedPanda\):.*?return np\.array\((\[[^\]]*\])\)", re.DOTALL)
DEFAULT_QPOS = np.array([0.0, -1.61037389e-01, 0.00, -2.44459747e00, 0.00, 2.22675220e00, np.pi / 4])

# The gated distributions. Magnitude bins carry a test range check and a per-bin upper (R5) check.
MAGNITUDES = {
    "camera": ("camera_angle_deg", "camera_distance_frac"),
    "robot": ("robot_offset_rad",),
    "noise": ("noise_severity",),
    "light": ("light_change",),
    "layout": ("layout_magnitude",),
    "language": ("language_edit", "language_jaccard_dist"),
}
CATEGORIES = {
    "camera": ("camera_family",),
    "noise": ("noise_type",),
    "light": ("light_shadow_lights",),
    "background": ("background_family", "background_kind"),
    "layout": ("layout_kind",),
}
VAR_FACTOR = {v: f for table in (MAGNITUDES, CATEGORIES) for f, vs in table.items() for v in vs}


# ---------- per-case magnitudes ----------


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def axis_quat(axis, degrees):
    half = math.radians(degrees) / 2
    return np.array([math.cos(half), *(math.sin(half) * np.array(axis))])


def rotate(q, v):
    return qmul(qmul(q, np.r_[0.0, v]), q * np.array([1, -1, -1, -1]))[1:]


def camera_pose(problem, view):
    h, v, s, r, e = (float(x) for x in view)
    pos, quat = (np.array(x, dtype=float) for x in BASE_CAMERAS[problem])
    if v != 0:
        up_q = axis_quat((0, 1, 0), -v)
        pos = np.round(rotate(up_q, pos - PIVOT) + PIVOT, DECIMALS)
        quat = np.round(qmul(up_q, quat), DECIMALS)
    around = axis_quat((0, 0, 1), h)
    pos, quat = np.round(rotate(around, pos), DECIMALS), np.round(qmul(around, quat), DECIMALS)
    if s / 100 != 1.0:
        pos = np.round(PIVOT + (pos - PIVOT) * (s / 100), DECIMALS)
    if r != 0:
        quat = np.round(qmul(axis_quat((0, 0, 1), r), quat), DECIMALS)
    if e != 0:
        quat = np.round(qmul(axis_quat((0, 1, 0), -e), quat), DECIMALS)
    return pos, quat


def circular(a):
    a = abs(a) % 360
    return min(a, 360 - a)


def camera_magnitude(problem, view):
    """Angle: SO(3) geodesic between the case's and the base agentview orientation (deg). Distance: |S/100 - 1|, the
    relative change of the camera's distance to the pivot. Family: orbit (H or V), distance (S), turn_tilt (R or E)."""
    base_pos, base_q = camera_pose(problem, NOMINAL_VIEW)
    pos, q = camera_pose(problem, view)
    dot = abs(float(np.dot(q / np.linalg.norm(q), base_q / np.linalg.norm(base_q))))
    h, v, s, r, e = view
    fams = [n for n, on in (("orbit", h or v), ("distance", s != NOMINAL_VIEW[2]), ("turn_tilt", r or e)) if on]
    return {
        "camera_angle_deg": math.degrees(2 * math.acos(min(1.0, dot))),
        "camera_distance_frac": abs(s / 100 - 1),
        "camera_angle_max_deg": max(circular(h), abs(v), circular(r), circular(e)),
        "camera_position_m": float(np.linalg.norm(pos - base_pos)),
        "camera_family": "+".join(fams) or "none",
    }


def robot_classes(paths):
    out = {}
    for p in paths:
        for m in ROBOT_CLASS.finditer(Path(p).read_text()):
            out[int(m.group(1))] = np.array([float(x) for x in re.split(r"[,\s]+", m.group(2).strip("[] \n")) if x])
    return out


def robot_magnitude(qpos):
    d = qpos - DEFAULT_QPOS
    # rounded to 1e-4 rad: the authors' classes are radius x unit direction, printed to 8 decimals
    return {
        "robot_offset_rad": round(float(np.linalg.norm(d)), 4),
        "robot_offset_max_joint_rad": float(np.max(np.abs(d))),
    }


def noise_magnitude(n):
    return {"noise_type": NOISE_TYPES[(n - 1) // NOISE_BAND], "noise_severity": (n - 1) % NOISE_BAND + 1}


def lights(xml_bytes):
    import defusedxml.ElementTree as ET

    out = {}

    def vec(lt, key, default):
        return np.array([float(x) for x in lt.get(key, default).split()])

    for lt in ET.fromstring(xml_bytes).findall(".//light"):
        out[lt.get("name")] = {
            "diffuse": vec(lt, "diffuse", "0.7 0.7 0.7"),
            "specular": vec(lt, "specular", "0.3 0.3 0.3"),
            "dir": vec(lt, "dir", "0 0 -1"),
            "castshadow": lt.get("castshadow", "true") == "true",
            "directional": lt.get("directional", "false") == "true",
        }
    return out


def light_magnitude(xml_bytes, base_bytes):
    """Per light matched by name to the base scene's: mean absolute change of diffuse and of specular (0-1 scale, mean
    over RGB, then over lights), direction change (deg), lights casting shadows (base casts none). light_change, the
    binned scalar, is the mean over lights of |d diffuse| + |d specular| (0-2 scale)."""
    new, base = lights(xml_bytes), lights(base_bytes)
    names = [n for n in new if n in base]
    if not names:
        raise ValueError("light XML shares no light name with its base scene")
    dd = [float(np.mean(np.abs(new[n]["diffuse"] - base[n]["diffuse"]))) for n in names]
    ds = [float(np.mean(np.abs(new[n]["specular"] - base[n]["specular"]))) for n in names]
    ang = []
    for n in names:
        a, b = new[n]["dir"], base[n]["dir"]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        ang.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return {
        "light_change": float(np.mean(np.add(dd, ds))),
        "light_diffuse_change": float(np.mean(dd)),
        "light_specular_change": float(np.mean(ds)),
        "light_dir_change_deg": float(np.mean(ang)),
        "light_shadow_lights": str(sum(new[n]["castshadow"] for n in new)),
        "light_directional_flips": sum(new[n]["directional"] != base[n]["directional"] for n in names),
    }


def background_category(stem, problem_cls, xml_bytes):
    tex = up.texture_files(xml_bytes) if xml_bytes else {}
    surface = tex.get("tex-table") or problem_cls.get("floor_style") or ""
    return {"background_family": up.texture_family(surface), "background_kind": "tb" if "_tb_" in stem else "table"}


def layout_magnitude(case, base):
    """Distractors: objects the case's BDDL declares that its base task's does not. Displacement: largest shift (m) of
    a region centre named in both BDDLs. layout_magnitude is the number of added objects for a distractor case and the
    shift in cm for a displacement case; layout_kind keeps the two apart, so their bins never mix."""
    base_objs = {o for o, _ in base["objects"]}
    added = sorted(t for o, t in case["objects"] if o not in base_objs)
    shifts = [math.dist(c, base["regions"][k]) for k, c in case["regions"].items() if k in base["regions"]]
    shift = max(shifts) if shifts else 0.0
    kind = "distractor" if added else "displacement"
    return {
        "layout_kind": kind,
        "layout_added": len(added),
        "layout_added_types": added,
        "layout_shift_m": shift,
        "layout_magnitude": float(len(added)) if kind == "distractor" else 100.0 * shift,
    }


def language_magnitude(text, base_text):
    from rapidfuzz.distance import Levenshtein

    t, t0 = up.norm_text(text), up.norm_text(base_text)
    w, w0 = set(t.split()), set(t0.split())
    return {
        "language_edit": float(Levenshtein.normalized_distance(t, t0)),
        "language_jaccard_dist": 1.0 - len(w & w0) / len(w | w0),
        "language_text_norm": t,
    }


class Context:
    """Everything a magnitude needs besides the case row: the authors' repo, scene XML roots, robot classes."""

    def __init__(self, repo, xml_roots, extra_robot_classes=()):
        self.repo = Path(repo)
        self.bddl_root = self.repo / "libero/libero/bddl_files"
        self.xml_roots = [Path(x) for x in xml_roots]
        self.classes = up.load_problem_classes(self.repo)
        robots = self.repo / "libero/libero/envs/robots/mounted_panda.py"
        self.robots = robot_classes([robots, *extra_robot_classes])
        self._bddl = {}

    def bddl(self, path):
        path = Path(path)
        if path not in self._bddl:
            self._bddl[path] = up.parse_bddl(path)
        return self._bddl[path]

    def xml(self, key, override=None):
        if override:
            return Path(override).read_bytes()
        for root in self.xml_roots:
            if (root / key).exists():
                return (root / key).read_bytes()
        raise FileNotFoundError(f"scene XML {key} under none of {self.xml_roots}")


def bddl_hash(path):
    return hashlib.sha256(" ".join(Path(path).read_text().split()).encode()).hexdigest()


def case_record(row, ctx, bddl_root=None):
    """Magnitudes, categories and copy signatures of one case, from its files only."""
    axis = AXES[row["axis"]]
    task = row["task"]
    base_path = ctx.bddl_root / f"{task}.bddl"
    base = ctx.bddl(base_path)
    bddl = Path(row["bddl"])
    if not bddl.is_absolute():
        bddl = Path(bddl_root or ctx.bddl_root.parent) / bddl
    rec = {
        "case_id": row["case_id"],
        "axis": axis,
        "suite": row["suite"],
        "task": task,
        "source": row.get("source"),
        "level": row.get("level"),
        "init_row": int(row.get("init_row", 0)),
    }
    # The start row is part of the name and parametric keys: the same virtual name at
    # another row of the base task's init file is a new start state, not an exact duplicate of a test case.
    row_k = rec["init_row"]
    sigs = [f"name|{row['suite']}/{row['case_name']}|row{row_k}"]
    m = VIEW.search(row["case_name"])
    if axis in ("camera", "robot", "noise"):
        if m is None:
            raise ValueError(f"{row['case_id']}: no _view_..._initstate_ suffix")
        view = tuple(int(x) for x in m.groups()[:5])
        init, noise = int(m.group(6)), int(m.group(7) or 0)
        sigs.append(f"param|{task}|{view}|{init}|{noise}|row{row_k}")
        if axis == "camera":
            rec.update(camera_magnitude(base["problem"].lower(), view))
        elif axis == "robot":
            if init not in ctx.robots:
                raise ValueError(f"{row['case_id']}: no MountedPanda{init} class")
            rec.update(robot_magnitude(ctx.robots[init]))
        else:
            rec.update(noise_magnitude(noise))
        return rec, sigs
    case = ctx.bddl(bddl)
    sigs.append(f"bddl|{bddl_hash(bddl)}")
    if axis == "language":
        rec.update(language_magnitude(case["language"], base["language"]))
        sigs.append(f"text|{task}|{rec.pop('language_text_norm')}")
    elif axis == "layout":
        rec.update(layout_magnitude(case, base))
    else:
        cls = ctx.classes.get(case["problem"].lower(), {})
        key = cls.get("scene_xml")
        xml_bytes = ctx.xml(key, row.get("scene_xml")) if (key or row.get("scene_xml")) else None
        if xml_bytes is not None:
            sigs.append(f"scene|{task}|{hashlib.sha256(xml_bytes).hexdigest()}")
        if axis == "light":
            base_key = ctx.classes[base["problem"].lower()]["scene_xml"]
            rec.update(light_magnitude(xml_bytes, ctx.xml(base_key)))
        else:
            rec.update(background_category(Path(bddl).stem, cls, xml_bytes))
            if xml_bytes is None:
                sigs.append(f"floor|{task}|{cls.get('floor_style')}|{cls.get('wall_style')}")
    return rec, sigs


def test_rows(catalog):
    for line in Path(catalog).read_text().splitlines():
        r = json.loads(line)
        yield {
            "case_id": r["key"],
            "axis": r["axis"],
            "suite": r["suite"],
            "task": r["task"],
            "case_name": r["case_name"],
            "bddl": r["bddl"]["relpath"],
            "level": r["difficulty"],
            "init_row": r["initial_state"]["row"],
        }


def test_records(ctx, catalog):
    recs, sigs = [], set()
    for row in test_rows(catalog):
        rec, s = case_record(row, ctx)
        recs.append(rec)
        sigs.update(s)
    return recs, sigs


# ---------- binning, shares, statistics ----------


def bin_edges(values):
    v = np.asarray(values, dtype=float)
    distinct = np.unique(v)
    if len(distinct) <= DISCRETE_MAX:
        return {"kind": "values", "values": [float(x) for x in distinct]}
    zero = float(np.mean(v == 0)) >= ZERO_SHARE_MIN
    pos = v[v > 0] if zero else v
    edges = sorted({float(np.quantile(pos, q)) for q in QUANTILES})
    return {"kind": "edges", "zero_bin": zero, "edges": edges, "min": float(v.min()), "max": float(v.max())}


def bin_of(value, spec):
    if spec["kind"] == "values":
        return f"={value:g}" if any(abs(value - x) < TOL for x in spec["values"]) else f"={value:g}(not in test)"
    if spec["zero_bin"] and value == 0:
        return "b0:=0"
    edges = spec["edges"]
    i = int(np.searchsorted(edges, value - TOL, side="left"))
    lo = "0" if (i == 0 and spec["zero_bin"]) else (f"{spec['min']:g}" if i == 0 else f"{edges[i - 1]:.4g}")
    hi = f"{edges[i]:.4g}" if i < len(edges) else f"{spec['max']:g}"
    return f"b{i + int(spec['zero_bin'])}:({lo},{hi}]" if i else f"b{int(spec['zero_bin'])}:[{lo},{hi}]"


def variables(rec, specs):
    """The gated variables of one record: (name, list of values). Distractor types count once per added object."""
    out = [("suite", [rec["suite"]]), ("task", [rec["task"]]), ("factor", [rec["axis"]])]
    for mag in MAGNITUDES.get(rec["axis"], ()):
        if rec["axis"] == "layout":
            out.append((f"bin:{mag}", [f"{rec['layout_kind']}:{bin_of(rec[mag], specs[rec['layout_kind']])}"]))
        else:
            out.append((f"bin:{mag}", [bin_of(rec[mag], specs[mag])]))
    for cat in CATEGORIES.get(rec["axis"], ()):
        out.append((f"cat:{cat}", [rec[cat]]))
    if rec["axis"] == "layout" and rec["layout_kind"] == "distractor":
        out.append(("cat:distractor_type", rec["layout_added_types"]))
    return out


def distributions(recs, specs, cached=None):
    counts = collections.defaultdict(collections.Counter)
    for i, r in enumerate(recs):
        for name, vals in cached[i] if cached is not None else variables(r, specs):
            counts[name].update(vals)
    return counts


def shares(counter):
    tot = sum(counter.values())
    return {k: v / tot for k, v in counter.items()} if tot else {}


def tv(a, b):
    pa, pb = shares(a), shares(b)
    return 0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb))


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        idx = x == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def largest_remainder(counts, total):
    """Integer quotas proportional to counts summing to total; ties broken by key order."""
    tot = sum(counts.values())
    raw = {k: total * v / tot for k, v in counts.items()}
    q = {k: math.floor(x) for k, x in raw.items()}
    rest = total - sum(q.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), str(k)))[:rest]:
        q[k] += 1
    return q


def cell(rec):
    return (rec["axis"], rec["suite"], rec["task"])


def null_bounds(recs, specs, n, draws=NULL_DRAWS, seed=NULL_SEED):
    """Per gated variable: the 95th percentile of TV(test, subsample) over `draws` stratified subsamples of size n.
    Stratified like the set: each (factor, suite, task) cell gets its largest-remainder quota of n and is filled by
    draws WITH replacement from test's cases of that cell (n is about test's size, so draws without replacement would
    return test itself). Per magnitude bin: the 95th percentile of (subsample share - test share), the R5 upper
    bound."""
    rng = np.random.default_rng(seed)
    cached = [variables(r, specs) for r in recs]
    by_cell = collections.defaultdict(list)
    for i, r in enumerate(recs):
        by_cell[cell(r)].append(i)
    quota = largest_remainder({k: len(v) for k, v in by_cell.items()}, n)
    ref = distributions(recs, specs)
    ref_by_factor = factor_bin_counts(recs, specs)
    tvs = collections.defaultdict(list)
    excess = collections.defaultdict(list)
    for _ in range(draws):
        sub = []
        for k, rows in sorted(by_cell.items()):
            sub.extend(rows[i] for i in rng.integers(0, len(rows), size=quota[k]))
        sub_vars = [cached[i] for i in sub]
        d = distributions(sub, specs, sub_vars)
        for name in ref:
            tvs[name].append(tv(d[name], ref[name]))
        for key, cnt in d.items():
            if not key.startswith("bin:"):
                continue
            pt, ps = shares(ref_by_factor[key]), shares(cnt)
            for b in pt:
                excess[(key, b)].append(ps.get(b, 0.0) - pt[b])
    return (
        {k: float(np.percentile(v, NULL_PERCENTILE)) for k, v in tvs.items()},
        {k: float(np.percentile(v, NULL_PERCENTILE)) for k, v in excess.items()},
        quota,
    )


def factor_bin_counts(recs, specs):
    """(factor, magnitude variable) -> Counter of bins, over that factor's cases."""
    out = collections.defaultdict(collections.Counter)
    for r in recs:
        for name, vals in variables(r, specs):
            if name.startswith("bin:"):
                out[name].update(vals)
    return out


def magnitude_specs(recs):
    specs = {}
    for axis, mags in MAGNITUDES.items():
        rs = [r for r in recs if r["axis"] == axis]
        for mag in mags:
            if axis == "layout":
                for kind in ("distractor", "displacement"):
                    specs[kind] = bin_edges([r[mag] for r in rs if r["layout_kind"] == kind])
            else:
                specs[mag] = bin_edges([r[mag] for r in rs])
    return specs


def magnitude_ranges(recs):
    out = {}
    for axis, mags in MAGNITUDES.items():
        rs = [r for r in recs if r["axis"] == axis]
        for mag in mags:
            groups = (
                {k: [r for r in rs if r["layout_kind"] == k] for k in ("distractor", "displacement")}
                if axis == "layout"
                else {mag: rs}
            )
            for g, grs in groups.items():
                v = [r[mag] for r in grs]
                out[g] = {"min": float(min(v)), "max": float(max(v))}
    return out


def level_agreement(recs):
    """Spearman between each magnitude and the authors' level (1-5) on test, plus each level's median magnitude."""
    keys = {
        "camera": (
            "camera_angle_deg",
            "camera_distance_frac",
            "camera_angle_max_deg",
            "camera_position_m",
        ),
        "robot": ("robot_offset_rad", "robot_offset_max_joint_rad"),
        "noise": ("noise_severity",),
        "light": (
            "light_change",
            "light_diffuse_change",
            "light_specular_change",
            "light_dir_change_deg",
            "light_shadow_lights",
        ),
        "layout": ("layout_added", "layout_shift_m"),
        "language": ("language_edit", "language_jaccard_dist"),
    }
    out = {}
    for axis, ks in keys.items():
        rs = [r for r in recs if r["axis"] == axis and isinstance(r["level"], int)]
        for k in ks:
            sub = rs
            if k == "layout_added":
                sub = [r for r in rs if r["layout_kind"] == "distractor"]
            if k == "layout_shift_m":
                sub = [r for r in rs if r["layout_kind"] == "displacement"]
            lv = [r["level"] for r in sub]
            mg = [float(r[k]) for r in sub]
            med = {
                str(lev): round(float(np.median([m for m, l2 in zip(mg, lv, strict=True) if l2 == lev])), 4)
                for lev in sorted(set(lv))
            }
            out[f"{axis}:{k}"] = {"cases": len(sub), "spearman": round(spearman(mg, lv), 3), "median_by_level": med}
        if axis == "noise":
            for t in NOISE_TYPES:
                sub = [r for r in rs if r["noise_type"] == t]
                out[f"noise:severity within {t}"] = {
                    "cases": len(sub),
                    "spearman": round(spearman([r["noise_severity"] for r in sub], [r["level"] for r in sub]), 3),
                }
    return out


def per_factor_suite_bins(recs, specs):
    out = collections.defaultdict(collections.Counter)
    for r in recs:
        for name, vals in variables(r, specs):
            if name.startswith(("bin:", "cat:")):
                for v in vals:
                    out[(name, r["suite"])][v] += 1
    return out


def reference(args):
    ctx = Context(args.repo, args.xml_root)
    recs, _ = test_records(ctx, args.catalog)
    specs = magnitude_specs(recs)
    bounds, excess, quota = null_bounds(recs, specs, args.n, args.draws)
    dist = distributions(recs, specs)
    fsb = per_factor_suite_bins(recs, specs)
    cell_quota = collections.defaultdict(dict)
    for (axis, suite, task), q in sorted(quota.items()):
        cell_quota[f"{axis}|{suite}"][task] = q
    bin_quota = {}
    for (name, suite), cnt in sorted(fsb.items()):
        var = name.split(":", 1)[1]
        if var == "distractor_type":
            continue  # counted per added object, not per case: matched as a share, no quota
        factor = VAR_FACTOR[var]
        q_fs = sum(v for (a, s, _), v in quota.items() if a == factor and s == suite)
        bin_quota[f"{name}|{suite}"] = {
            "test_cases": dict(sorted(cnt.items())),
            "test_share": {k: round(v / sum(cnt.values()), 4) for k, v in sorted(cnt.items())},
            "quota": dict(sorted(largest_remainder(cnt, q_fs).items())),
        }
    out = {
        "what": "LIBERO-Plus-Plus: matching gates from LIBERO-Plus test metadata, aggregates only",
        "test_cases": len(recs),
        "set_size": args.n,
        "null": {"draws": args.draws, "seed": NULL_SEED, "percentile": NULL_PERCENTILE, "with_replacement": True},
        "rank_subset": {"size": RANK_SUBSET, "salt": RANK_SALT, "strata": "factor x suite x task"},
        "sources": {k: sorted(v) for k, v in SOURCES.items()},
        "bin_specs": specs,
        "ranges": magnitude_ranges(recs),
        "level_agreement": level_agreement(recs),
        "test_distributions": {k: dict(sorted(v.items())) for k, v in sorted(dist.items()) if k != "task"},
        "test_task_cases": dict(sorted(dist["task"].items())),
        "tv_bounds": {k: round(v, 5) for k, v in sorted(bounds.items())},
        "bin_upper_excess": {f"{k[0]}|{k[1]}": round(v, 5) for k, v in sorted(excess.items())},
        "cell_quota": dict(cell_quota),
        "bin_quota": bin_quota,
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    if args.records_out:
        Path(args.records_out).write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"wrote {args.out}: {len(recs)} test cases, {len(bounds)} TV gates")


# ---------- the gate check ----------


def gate(set_recs, set_sigs, test_sigs, test_recs, ref):
    """All refusals for a built set. Empty list = PASS."""
    specs = ref["bin_specs"]
    fails, report = [], {}
    bad_source = [r["case_id"] for r in set_recs if r.get("source") not in SOURCES[r["axis"]]]
    if bad_source:
        fails.append(f"source: {len(bad_source)} cases without a valid source tag for their factor")
    copies = [cid for cid, s in set_sigs.items() if s & test_sigs]
    if copies:
        fails.append(f"copy: {len(copies)} cases copy a test case (name, parametric draw, BDDL, scene or text)")
    ids = [r["case_id"] for r in set_recs]
    if len(ids) != len(set(ids)):
        fails.append("ids: duplicate case_id")
    for r in set_recs:
        for mag in MAGNITUDES.get(r["axis"], ()):
            g = r["layout_kind"] if r["axis"] == "layout" else mag
            rng = ref["ranges"][g]
            if not rng["min"] - TOL <= r[mag] <= rng["max"] + TOL:
                report.setdefault("out_of_range", collections.Counter())[g] += 1
    if report.get("out_of_range"):
        fails.append(f"range: magnitudes outside test's range {dict(report['out_of_range'])}")
    n = len(set_recs)
    bounds, excess = ref["tv_bounds"], ref["bin_upper_excess"]
    if n != ref["set_size"]:
        bounds, ex, _ = null_bounds(test_recs, specs, n)
        excess = {f"{k[0]}|{k[1]}": v for k, v in ex.items()}
        report["bounds_recomputed_for_n"] = n
    got = distributions(set_recs, specs)
    want = distributions(test_recs, specs)
    # Suite, task and factor must hit the cell quotas exactly; their stored TV bounds are that rounding,
    # cut to 5 decimals, so an exact set can read a hair above them (draw v10: 0.000724 v 0.00072).
    quota = {
        (a, s, t): q for fs, tasks in ref["cell_quota"].items() for a, s in [fs.split("|")] for t, q in tasks.items()
    }
    cells_exact = sum(quota.values()) == n and collections.Counter(map(cell, set_recs)) == collections.Counter(quota)
    report["cells_exact"] = cells_exact
    report["tv"] = {}
    for name, bound in sorted(bounds.items()):
        t = tv(got[name], want[name])
        ok = t <= bound + TOL or (name in QUOTA_GATED and cells_exact)
        report["tv"][name] = {"tv": round(t, 5), "bound": round(bound, 5), "pass": ok}
        if not ok:
            fails.append(f"tv: {name} {t:.4f} > bound {bound:.4f}")
    report["bin_excess"] = {}
    got_fb, want_fb = factor_bin_counts(set_recs, specs), factor_bin_counts(test_recs, specs)
    for name, cnt in want_fb.items():
        pt, ps = shares(cnt), shares(got_fb.get(name, collections.Counter()))
        for b, share in pt.items():
            bound = excess.get(f"{name}|{b}", 0.0)
            ex = ps.get(b, 0.0) - share
            report["bin_excess"][f"{name}|{b}"] = {"excess": round(ex, 5), "bound": round(bound, 5)}
            if ex > bound + TOL:
                fails.append(f"bin: {name} {b} share exceeds test's by {ex:.4f} > {bound:.4f} (R5)")
        extra = set(ps) - set(pt)
        if extra:
            fails.append(f"bin: {name} has bins test lacks: {sorted(extra)}")
    report["per_source"] = dict(collections.Counter(f"{r['axis']}|{r.get('source')}" for r in set_recs))
    return fails, report


def check(args):
    ref = json.loads(Path(args.reference).read_text())
    ctx = Context(args.repo, args.xml_root, args.robot_classes)
    test_recs, test_sigs = test_records(ctx, args.catalog)
    set_recs, set_sigs = [], {}
    for line in Path(args.set).read_text().splitlines():
        row = json.loads(line)
        rec, sigs = case_record(row, ctx, args.bddl_root)
        set_recs.append(rec)
        set_sigs[rec["case_id"]] = set(sigs)
    fails, report = gate(set_recs, set_sigs, test_sigs, test_recs, ref)
    verdict = {"verdict": "REFUSED" if fails else "PASS", "cases": len(set_recs), "failures": fails, **report}
    text = json.dumps(verdict, indent=1, default=dict)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(verdict["verdict"], *fails, sep="\n")
    return 1 if fails else 0


# ---------- what the unused pool can fill (build constraints) ----------

POOL_AXIS = {
    "light": "Light Conditions",
    "table": "Background Textures",
    "tb": "Background Textures",
    "add": "Objects Layout",
    "level": "Objects Layout",
    "language": "Language Instructions",
}
NEAR = 0.2  # unused_pool.py NEAR_RATIO: normalised Levenshtein at or below this is "near"
TEST_TEXT_KEY = "test_language_rewordings_used"


def language_clean(feat):
    """R3: a pool rewording counts only when it is neither exact nor near any training file; `strict` also clear of
    every test rewording."""
    ov = feat.get("overlap", {})
    train = all(not v["exact"] and v["dist"] > NEAR for k, v in ov.items() if k != TEST_TEXT_KEY)
    test = ov.get(TEST_TEXT_KEY, {"exact": False, "dist": 1.0})
    return train, train and not test["exact"] and test["dist"] > NEAR


def clean_language_stems(pool_rows):
    """Sorted "<suite>/<stem>" of the unused, non-copy pool rewordings clear of every training file and test (R3)."""
    return sorted(
        f"{r['suite']}/{r['file'].removesuffix('.bddl')}"
        for r in pool_rows
        if r["factor"] == "language" and not r["used"] and not r["copy_file"] and language_clean(r["feat"])[1]
    )


def pool_fill(args):
    """Per (gated variable, suite, bin): test's quota at the set size, the unused instances that fall in that bin, what
    they can fill (one case per instance) and the shortfall. Aggregates only."""
    ref = json.loads(Path(args.reference).read_text())
    ctx = Context(args.repo, args.xml_root)
    specs = ref["bin_specs"]
    avail = collections.defaultdict(collections.Counter)
    instances = collections.Counter()
    for line in Path(args.pool_jsonl).read_text().splitlines():
        r = json.loads(line)
        if r["used"] or r["copy_file"] or r["factor"] not in POOL_AXIS:
            continue
        tags = ["all"]
        if r["factor"] == "language":
            train, strict = language_clean(r["feat"])
            tags = ["all"] + (["train_clean"] if train else []) + (["train_and_test_clean"] if strict else [])
        row = {
            "case_id": f"{r['suite']}/{r['file']}",
            "axis": POOL_AXIS[r["factor"]],
            "suite": r["suite"],
            "task": f"{r['suite']}/{r['base']}",
            "case_name": r["file"].removesuffix(".bddl"),
            "bddl": f"bddl_files/{r['suite']}/{r['file']}",
        }
        rec, _ = case_record(row, ctx)
        for name, vals in variables(rec, specs):
            if name.startswith(("bin:", "cat:")) and name != "cat:distractor_type":
                for t in tags:
                    avail[(t, name, r["suite"])][vals[0]] += 1
        for t in tags:
            instances[(t, rec["axis"])] += 1
    out = {"instances": {f"{t}|{a}": n for (t, a), n in sorted(instances.items())}, "fill": {}}
    for key, q in ref["bin_quota"].items():
        name, suite = key.rsplit("|", 1)
        factor = VAR_FACTOR[name.split(":", 1)[1]]
        if factor not in ("light", "background", "layout", "language"):
            continue
        for t in ("all", "train_clean", "train_and_test_clean") if factor == "language" else ("all",):
            a = avail[(t, name, suite)]
            rows = {
                b: {"quota": n, "pool": a.get(b, 0), "fill": min(n, a.get(b, 0)), "short": max(0, n - a.get(b, 0))}
                for b, n in q["quota"].items()
            }
            out["fill"][f"{t}|{key}"] = rows
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")
    if args.clean_stems_out:  # language.py's test-clean-stems.json: the pool rewordings a language case may use
        stems = clean_language_stems(json.loads(line) for line in Path(args.pool_jsonl).read_text().splitlines())
        Path(args.clean_stems_out).write_text(json.dumps(stems, indent=1))
        print(f"wrote {args.clean_stems_out} ({len(stems)} clean rewordings)")


# ---------- the rank-check subset (R6) ----------


def rank_subset(rows, manifest_sha256, size=RANK_SUBSET):
    """Per (factor, suite, task) stratum its largest-remainder share of `size`; inside a stratum the cases with the
    smallest sha256("<salt>:<frozen manifest sha256>:<case_id>"). The manifest hash exists only after the freeze, so
    no one building the set can steer which cases enter."""
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(r["axis"], r["suite"], r["task"])].append(r["case_id"])
    quota = largest_remainder({k: len(v) for k, v in strata.items()}, size)

    def key(cid):
        return hashlib.sha256(f"{RANK_SALT}:{manifest_sha256}:{cid}".encode()).hexdigest()

    return sorted(cid for k, ids in strata.items() for cid in sorted(ids, key=key)[: quota[k]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "check"):
        p = sub.add_parser(name)
        p.add_argument("--repo", type=Path, required=True)
        p.add_argument("--catalog", type=Path, required=True)
        p.add_argument("--xml-root", type=Path, action="append", required=True)
        if name == "reference":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--records-out", type=Path)
            p.add_argument("--n", type=int, default=SET_SIZE)
            p.add_argument("--draws", type=int, default=NULL_DRAWS)
        else:
            p.add_argument("--set", type=Path, required=True)
            p.add_argument("--reference", type=Path, required=True)
            p.add_argument("--bddl-root", type=Path)
            p.add_argument("--robot-classes", type=Path, action="append", default=[])
            p.add_argument("--out", type=Path)
    p = sub.add_parser("pool")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--xml-root", type=Path, action="append", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--pool-jsonl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clean-stems-out", type=Path, help="also write the train- and test-clean language stems here")
    p = sub.add_parser("rank-subset")
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "reference":
        reference(args)
        return 0
    if args.cmd == "check":
        return check(args)
    if args.cmd == "pool":
        pool_fill(args)
        return 0
    rows = [json.loads(line) for line in args.set.read_text().splitlines()]
    rows = [{**r, "axis": AXES.get(r["axis"], r["axis"])} for r in rows]
    ids = rank_subset(rows, args.manifest_sha256)
    args.out.write_text(
        json.dumps({"salt": RANK_SALT, "manifest_sha256": args.manifest_sha256, "case_ids": ids}) + "\n"
    )
    print(f"{len(ids)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
