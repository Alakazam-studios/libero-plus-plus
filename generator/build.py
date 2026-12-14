# ABOUTME: Builder of LIBERO-Plus-Plus, the new LIBERO-Plus test set: parametric camera/robot/noise draws, the
# ABOUTME: authors' unused light/background/layout files and their extension, the roster, files tree and blind gate.
"""Blind to test: reads gates-reference.json (aggregates), the authors' repo code and assets, the 40 base BDDLs and the
2,720 unused BDDLs only. Never starts a simulator. Never reads the catalog, the task map or a used test file.

Run (python 3.12 for the authors' bddl parser):
  uv run --no-project --python 3.12 --with bddl==1.0.1 --with future --with numpy --with defusedxml --with rapidfuzz \\
      --with pulp==2.9.0 python build.py --out $LPP_WORK_DIR/draw [--attempt N] [--bump bump.json] \\
      [--max-attempts 5]

--bump: copy exclusions of earlier draws (slot -> next attempt, refused pool files, refused (task, class) pairs);
--refused + --prev-roster add the blind gate's latest refusals to them (written to <out>/copy-exclusions.json).
Every attempt's blind gate verdict is appended to <out>/attempts.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.util
import io
import json
import math
import pickle
import re
import shutil
import sys
import types
import zipfile
from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates
import language as lang
import paths
import unused_pool as up

HERE = Path(__file__).resolve().parent

REPO = paths.LIBERO_PLUS_REPO
LIB = REPO / "libero/libero"
POOL_DIR = paths.POOL_DIR
UNUSED_STEMS = POOL_DIR / "unused_stems.txt"
POOL_XML = POOL_DIR / "xml"
ASSETS_LISTING = POOL_DIR / "assets_listing.json"
REFERENCE = HERE / "gates-reference.json"

SALT = "libero-plus-heldout-v1"
ORIGIN = "libero-plus-heldout-v1"
FACTOR_AXIS = {v: k for k, v in gates.AXES.items()}
LAYOUT_INITS = {}  # --layout-inits: bank relpath -> (sha256, local file) of every layout case the preflight passed
WRITER_TEMPLATE = None  # set by --writer-template for the whole run (draw v14 on: template v4)
PENDING = ("language",)  # the factor a draw may leave short (writer rounds open); reported, never redrawn against
NOMINAL = (0, 0, 100, 0, 0)
# Camera field values test uses (README, Gates): H 1-359, V 0 or 15, S 115-200, R and E 0 or +-2..10 step 2.
CAM_H = range(1, 360)
CAM_V = (0, 15)
CAM_S = range(115, 201)
CAM_RE = (0, 2, 4, 6, 8, 10, -2, -4, -6, -8, -10)
NOISE_ROWS = range(1, 50)  # noise cases start from a new init row 1..49 (test uses row 0)
EXT_INDEX = 9001  # extended files are numbered from here, far above the authors' numbering
HARNESS_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
WAIT_STEPS = 10
TABLE_HALF = {  # (x, y) half-extents of each arena's table, problems/*.py table_full_size
    "main_table": (0.5, 0.6),
    "kitchen_table": (0.5, 0.6),
    "study_table": (0.5, 0.6),
    "living_room_table": (0.35, 0.8),
}
EDGE_MARGIN = 0.05  # a moved region keeps this far (m) from the table edge
MIN_ADD_POINTS = 2  # a box of the authors' add points needs at least two
EDGE_EPS = 1e-5  # m: a drawn shift keeps this far inside its bin, so 6-decimal rounding cannot cross an edge
SMALL_SHIFT = 0.02  # displacement: the other regions move at most this (m), as in the authors' level files
TB_CLASS = re.compile(r"_Wall|_bg_|Combined")
# Layout preflight (simulator settle of every extended layout case, 339 of 1,103 extended cases failed):
# boxed_ink_cartridge dropped 0.2525 m on every case and seed against the 0.25 m bound, an asset offset; the bound stays
EXCLUDED_ADD_TYPES = frozenset({"boxed_ink_cartridge"})
# Layout preflight v15 (339 replacements, 196 failed), read on LIBERO-Plus-Plus cases only:
# - boxed_ink_cartridge__3 is the same asset: 78 of the 87 cases holding it failed, every one on the same drop. Every
#   variant (<type>__<n>) of an excluded type is excluded, as an added category and in the parent file.
# - reach: no grasp point farther than 0.80 m (xy) from the robot base passed; none nearer failed. Bases fitted to the
#   recorded targets and distances (bddl region coordinates are world x, y on every arena).
# - settle: an added object whose centre sat under 0.12 m from another placed object moved in 36 % of cases, at 0.15 m
#   or more in 5 %.
ROBOT_BASE_XY = {
    "main_table": (-0.66, 0.0),
    "kitchen_table": (-0.66, 0.0),
    "living_room_table": (-0.51, 0.0),
    "floor": (-0.6, 0.0),
}
REACH_XY = 0.78  # m: a moved region keeps every corner this near the robot base (0.80 m passed, 2 cm margin)
GAP_LADDER = (0.15, 0.12, 0.10)  # m: candidate redraws try the widest object gap first, then the next
REGION_RX = re.compile(r"\((\w+)\s*\(:target\s+(\w+)\)\s*\(:ranges\s*\(\s*\(([^)]*)\)")


# ---------- seeds ----------


def seed_of(*parts):
    return int(hashlib.sha256(":".join([SALT, *map(str, parts)]).encode()).hexdigest()[:16], 16)


def rng_of(*parts):
    return np.random.default_rng(seed_of(*parts))


def expand(quota):
    return [k for k, n in sorted(quota.items()) for _ in range(n)]


# ---------- the world: reference, tasks, unused files ----------


class World:
    def __init__(self, out):
        self.ref = json.loads(REFERENCE.read_text())
        self.specs = self.ref["bin_specs"]
        self.xml_dir = out.parent / "xml-cache"  # the authors' scene XMLs, fetched once, outside the draw
        self.ctx = gates.Context(REPO, [self.xml_dir, POOL_XML])
        self.classes = self.ctx.classes
        self.cells = {}  # (factor, suite) -> {task: quota}
        for key, tasks in self.ref["cell_quota"].items():
            f, s = key.split("|")
            self.cells[(f, s)] = tasks
        self.tasks = sorted({t for tasks in self.cells.values() for t in tasks})
        self.base = {t: self.ctx.bddl(LIB / "bddl_files" / f"{t}.bddl") for t in self.tasks}
        self.unused = collections.defaultdict(list)  # (factor tag, task) -> [relpath]
        for stem in UNUSED_STEMS.read_text().split():
            tag, base = up.factor_of(stem)
            for s in gates.SUITES:
                if (LIB / "bddl_files" / s / f"{stem}.bddl").exists():
                    self.unused[(tag, f"{s}/{base}")].append(f"bddl_files/{s}/{stem}.bddl")
        self._listing = None
        self.cache = {}
        self.excl = load_exclusions(None)  # copy refusals of earlier draws (none in a first draw)
        self.keep, self.prev_dir = {}, None
        self.lib = LIB
        self.writer_slots = []  # the language slots a draw leaves open, as writer requests (language.py)
        self.lang_cells = None  # a redraw's (task, language type) -> count, from the previous roster
        self.relax_bins = False  # a redraw may place a language case outside its suite's open bins (--relax-bins)
        self.pins = None  # [task, text(, "outside")] writer outputs placed before the solver (--pin-texts)
        self.template = WRITER_TEMPLATE  # only this template's writer outputs are used (--writer-template)
        self.surface_rules = WRITER_TEMPLATE is not None  # and those must hold letters, digits and spaces only
        for b in self.base.values():  # base scenes: the reference of every light magnitude
            self.fetch_xml(self.classes[b["problem"].lower()]["scene_xml"])

    def quota(self, name, suite):
        return dict(self.ref["bin_quota"][f"{name}|{suite}"]["quota"])

    def slots(self, factor, suite):
        return [(t, i) for t, n in sorted(self.cells[(factor, suite)].items()) for i in range(n)]

    def fetch_xml(self, key):
        """A scene XML of the authors' assets.zip (pinned revision), cached under <out>/xml."""
        if (self.xml_dir / key).exists() or (POOL_XML / key).exists():
            return
        if self._listing is None:
            self._listing = {
                e["name"].split("/assets/", 1)[1]: e
                for e in json.loads(ASSETS_LISTING.read_text())
                if "/assets/" in e["name"]
            }
        up.fetch_member(self._listing[key], self.xml_dir / key)


def bin_label(value, spec):
    return gates.bin_of(value, spec)


# ---------- parametric factors ----------


def view_name(task, view, init, noise=0):
    stem = task.split("/", 1)[1]
    name = f"{stem}_view_{'_'.join(str(v) for v in view)}_initstate_{init}"
    return name + (f"_noise_{noise}" if noise else "")


def camera_tables(world):
    """Per problem: every candidate view and its gated angle/distance bins (whole-number fields only)."""
    out = {}
    angle_max = world.ref["ranges"]["camera_angle_deg"]["max"]
    for problem in {b["problem"].lower() for b in world.base.values()}:
        cands = collections.defaultdict(list)
        views = [("orbit", (h, v, 100, 0, 0)) for h in CAM_H for v in CAM_V]
        views += [("turn_tilt", (0, 0, 100, r, e)) for r in CAM_RE for e in CAM_RE if r or e]
        views += [("distance", (0, 0, s, 0, 0)) for s in CAM_S]
        for fam, view in views:
            m = gates.camera_magnitude(problem, view)
            if m["camera_angle_deg"] > angle_max + gates.TOL:
                continue
            a = bin_label(m["camera_angle_deg"], world.specs["camera_angle_deg"])
            d = bin_label(m["camera_distance_frac"], world.specs["camera_distance_frac"])
            cands[(fam, d if fam == "distance" else a)].append(view)
        out[problem] = cands
    return out


def camera_cases(world, attempt, bump):
    tables = camera_tables(world)
    rows = []
    for suite in gates.SUITES:
        g = rng_of("alloc", "camera", suite, attempt)
        slots = world.slots("camera", suite)
        fams = expand(world.quota("cat:camera_family", suite))
        g.shuffle(fams)
        angle = [b for b in expand(world.quota("bin:camera_angle_deg", suite)) if not b.startswith("b0")]
        dist = [b for b in expand(world.quota("bin:camera_distance_frac", suite)) if not b.startswith("b0")]
        g.shuffle(angle)
        g.shuffle(dist)
        n_tt = fams.count("turn_tilt")
        low = [b for b in angle if b.startswith(("b1", "b2"))]
        tt_targets = low[:n_tt]
        rest = list(angle)
        for b in tt_targets:
            rest.remove(b)
        targets = {"turn_tilt": tt_targets, "orbit": rest, "distance": dist}
        order = g.permutation(len(slots))
        used = set()
        for k, idx in enumerate(order):
            task, i = slots[idx]
            fam = fams[k]
            pool = targets[fam]
            target = pool.pop() if pool else None
            slot = f"camera|{task}|{i}"
            problem = world.base[task]["problem"].lower()
            every = tables[problem].get((fam, target), [])
            if not [v for v in every if (task, v) not in used]:  # rounding left no target bin: any bin of the family
                every = [v for (f, _), vs in tables[problem].items() if f == fam for v in vs]
            cands = [v for v in every if (task, v) not in used]
            view = cands[rng_of(slot, attempt).integers(len(cands))]
            used.add((task, view))
            row = param_row("camera", suite, task, slot, attempt, view_name(task, view, 0), view=view)
            rows.append({**row, "_value": view, "_every": every})
    return redraw_refused(
        rows,
        bump,
        lambda r, v: param_row(
            "camera", r["suite"], r["task"], r["slot"], r["attempt"], view_name(r["task"], v, 0), view=v
        ),
    )


def robot_cases(world, attempt, bump):
    rows = []
    for suite in gates.SUITES:
        g = rng_of("alloc", "robot", suite, attempt)
        slots = world.slots("robot", suite)
        bins = expand(world.quota("bin:robot_offset_rad", suite))
        g.shuffle(bins)
        used = set()
        for k, idx in enumerate(g.permutation(len(slots))):
            task, i = slots[idx]
            band = round(float(bins[k].lstrip("=")) * 10)
            slot = f"robot|{task}|{i}"
            every = list(range(100 * (band - 1) + 1, 100 * band + 1))
            cands = [n for n in every if (task, n) not in used]
            n = cands[rng_of(slot, attempt).integers(len(cands))]
            used.add((task, n))
            row = param_row("robot", suite, task, slot, attempt, view_name(task, NOMINAL, n), robot=n)
            rows.append({**row, "_value": n, "_every": every})
    rows = redraw_refused(
        rows,
        bump,
        lambda r, n: param_row(
            "robot", r["suite"], r["task"], r["slot"], r["attempt"], view_name(r["task"], NOMINAL, n), robot=n
        ),
    )
    for r in rows:
        m = gates.robot_magnitude(world.ctx.robots[r["robot"]])
        assert m["robot_offset_rad"] == round(0.1 * math.ceil(r["robot"] / 100), 4), r["slot"]
    return rows


def redraw_refused(rows, bump, make):
    """Replace each refused slot (bump: slot -> attempt) after the first pass, so every case the copy check passed
    keeps its value. Redraws run in rounds, one per attempt number, in row order: round a draws, for every slot
    whose bump reaches a, from its target values minus every value its task holds or held, with the seed of
    (slot, a). A later round never changes an earlier round's draw, so a case passed at attempt 2 stays."""
    used = {(r["task"], r["_value"]) for r in rows}
    value = {r["slot"]: r["_value"] for r in rows}
    top = max([bump.get(r["slot"], r["attempt"]) for r in rows], default=0)
    for a in range(2, top + 1):
        for r in rows:
            if r["attempt"] < a <= bump.get(r["slot"], r["attempt"]):
                cands = [v for v in r["_every"] if (r["task"], v) not in used]
                value[r["slot"]] = cands[rng_of(r["slot"], a).integers(len(cands))]
                used.add((r["task"], value[r["slot"]]))  # a refused value stays barred for the task
    out = []
    for r in rows:
        last = bump.get(r["slot"], r["attempt"])
        out.append(
            make({**r, "attempt": last}, value[r["slot"]])
            if last != r["attempt"]
            else {k: v for k, v in r.items() if not k.startswith("_")}
        )
    return out


def noise_cases(world, attempt, bump):
    """Per suite, slot by slot (tasks interleaved), the unused (type, severity) level of the task whose type and
    severity bin are furthest below their quotas: test's ~40 noise cases per task fill 40 of its 50 levels, so a
    free pairing of type and bin collides and flattens the severity mix."""
    rows = []
    sev_spec = world.specs["noise_severity"]
    for suite in gates.SUITES:
        g = rng_of("alloc", "noise", suite, attempt)
        rem_type = collections.Counter(world.quota("cat:noise_type", suite))
        rem_bin = collections.Counter(world.quota("bin:noise_severity", suite))
        by_task = collections.defaultdict(list)
        for task, i in world.slots("noise", suite):
            by_task[task].append(i)
        order = []
        tasks = sorted(by_task)
        while any(by_task.values()):
            g.shuffle(tasks)
            order += [(t, by_task[t].pop(0)) for t in tasks if by_task[t]]
        used = set()
        for task, i in order:
            slot = f"noise|{task}|{i}"
            att = bump.get(slot, attempt)
            r = rng_of(slot, att)

            def score(n, r=r, rem_type=rem_type, rem_bin=rem_bin):
                typ = gates.NOISE_TYPES[(n - 1) // gates.NOISE_BAND]
                b = bin_label((n - 1) % gates.NOISE_BAND + 1, sev_spec)
                return (rem_type[typ] > 0 and rem_bin[b] > 0, rem_type[typ] * rem_bin[b], r.random())

            n = max((n for n in range(1, 51) if (task, n) not in used), key=score)
            used.add((task, n))
            rem_type[gates.NOISE_TYPES[(n - 1) // gates.NOISE_BAND]] -= 1
            rem_bin[bin_label((n - 1) % gates.NOISE_BAND + 1, sev_spec)] -= 1
            row_idx = int(NOISE_ROWS[r.integers(len(NOISE_ROWS))])
            rows.append(
                param_row("noise", suite, task, slot, att, view_name(task, NOMINAL, 0, n), noise=n, row=row_idx)
            )
    return rows


def param_row(factor, suite, task, slot, attempt, case_name, view=NOMINAL, robot=0, noise=0, row=0):
    return {
        "slot": slot,
        "factor": factor,
        "suite": suite,
        "task": task,
        "case_name": case_name,
        "source": "parametric",
        "attempt": attempt,
        "seed": seed_of(slot, attempt),
        "bddl_rel": f"bddl_files/{task}.bddl",
        "robot": robot,
        "row": row,
        "draw": {"view": list(view), "robot_variant_index": robot, "noise": noise, "init_row": row},
    }


# ---------- file factors: records of the unused pool ----------


def file_record(world, factor, task, relpath, scene_xml=None):
    suite = task.split("/")[0]
    row = {
        "case_id": f"{suite}/{Path(relpath).stem}",
        "axis": FACTOR_AXIS[factor],
        "suite": suite,
        "task": task,
        "case_name": Path(relpath).stem,
        "bddl": str(relpath),
        "scene_xml": scene_xml,
    }
    rec, _ = gates.case_record(row, world.ctx, bddl_root=LIB)
    return rec


def pool_records(world, factor, tags):
    out = []
    for task in world.tasks:
        for tag in tags:
            for rel in world.unused.get((tag, task), []):
                if factor in ("light", "background"):
                    cls = world.classes.get(world.ctx.bddl(LIB / rel)["problem"].lower(), {})
                    if cls.get("scene_xml"):
                        world.fetch_xml(cls["scene_xml"])
                rec = file_record(world, factor, task, rel)
                if in_range(world, rec):  # an authors' file milder or harsher than every test case is never used
                    out.append({"task": task, "rel": rel, "rec": rec})
                else:
                    world.cache.setdefault("out_of_range_pool", collections.Counter())[factor] += 1
    return out


def in_range(world, rec):
    for mag in gates.MAGNITUDES.get(rec["axis"], ()):
        g = rec["layout_kind"] if rec["axis"] == "layout" else mag
        lim = world.ref["ranges"][g]
        if not lim["min"] - gates.TOL <= rec[mag] <= lim["max"] + gates.TOL:
            return False
    return True


def var_value(world, factor, rec):
    """The binned magnitude label of a record (layout: kind-prefixed, as gates.variables)."""
    for name, vals in gates.variables(rec, world.specs):
        if name.startswith("bin:"):
            return vals[0]
    return None


# ---------- light: pool only (R7), trimmed to stay within test's bin shares (R5) ----------


def light_cases(world, out, attempt):
    """Pool first (R2, R7), then the authors' shipped light rigs (R9): the task's base BDDL with its problem class set
    to a registered light class of its arena (no new XML, no new class), up to test's (suite, bin), (suite, shadow
    lights) and task quotas, never past them."""
    pool = pool_records(world, "light", ["light"])
    for p in pool:
        p["bin"] = var_value(world, "light", p["rec"])
        p["cls"] = world.ctx.bddl(LIB / p["rel"])["problem"]
    rows, stats = [], collections.Counter({"pool_files": len(pool)})
    for suite in gates.SUITES:
        kept = kept_rows(world, out, "light", suite)
        rows += kept
        stats["kept"] += len(kept)
    if not world.keep.get("light"):
        first = light_pool_trimmed(world, attempt, pool)
        rows += [file_row("light", p["task"], p["rel"], "pool", attempt, p["rec"]) for p in first]
        stats["pool"] += len(first)
    rows, dropped = light_cell_trim(world, rows, attempt)
    stats["pool dropped from over-quota task cells"] = len(dropped)
    rows, swapped = light_shadow_swap(world, rows, attempt)
    stats["extended dropped for a shadow count only full cells can supply"] = len(swapped)
    for suite in gates.SUITES:
        rows += light_fill(world, out, attempt, suite, pool, rows, stats)
    for r in rows:
        problem = world.ctx.bddl(out / r["bddl_rel"] if (out / r["bddl_rel"]).exists() else LIB / r["bddl_rel"])
        cls = problem["problem"]
        r["rec"]["light_rig_class"] = cls
        r["rec"]["light_rig_xml"] = world.classes[cls.lower()]["scene_xml"]
    seed_rule = f"sha256('{SALT}:light-drop:<task>:{attempt}')[:16]"
    swap_rule = f"sha256('{SALT}:light-swap:<suite>:<shadow count>:{attempt}')[:16]"
    return rows, {
        **stats,
        "dropped_stems": dropped,
        "drop_seed_rule": seed_rule,
        "swapped_stems": swapped,
        "swap_seed_rule": swap_rule,
    }


def light_cell_trim(world, rows, attempt):
    """Exact task cells (README, Gates): in each (suite, task) cell holding more light
    cases than its quota, drop the excess pool cases by a seeded random choice inside the cell. Extended cases are
    never over a cell (the fill stops at the quota)."""
    quota = {t: q for s in gates.SUITES for t, q in world.cells[("light", s)].items()}
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    keep, dropped = [], []
    for task, rs in sorted(by_task.items()):
        excess = len(rs) - quota[task]
        pool = sorted((r for r in rs if r["source"] == "pool"), key=lambda r: r["bddl_rel"])
        if excess > 0:
            order = rng_of("light-drop", task, attempt).permutation(len(pool))
            gone = {pool[i]["bddl_rel"] for i in order[:excess]}
            dropped += sorted(Path(g).stem for g in gone)
            rs = [r for r in rs if r["bddl_rel"] not in gone]
        keep += rs
    return keep, dropped


def barred(world, task):
    """Classes a copy refusal bars on a task, and their scene XMLs: a class sharing a barred XML is barred too."""
    classes = {c for t, c in world.excl["bg_pairs"] if t == task}
    xmls = {world.classes[c]["scene_xml"] for c in classes if c in world.classes}
    return classes, xmls - {None}


def is_barred(world, task, cls):
    classes, xmls = barred(world, task)
    return cls.lower() in classes or world.classes.get(cls.lower(), {}).get("scene_xml") in xmls


def arena_shadows(world, arena, base):
    """Shadow-casting light counts the arena's shipped rigs give (the count depends on the rig alone)."""
    if arena not in _ARENA_SHADOWS:
        base_xml = world.ctx.xml(world.classes[base]["scene_xml"])
        _ARENA_SHADOWS[arena] = {
            gates.light_magnitude(world.ctx.xml(world.classes[c.lower()]["scene_xml"]), base_xml)["light_shadow_lights"]
            for c in light_classes()[arena]
        }
    return _ARENA_SHADOWS[arena]


_ARENA_SHADOWS = {}


def light_shadow_swap(world, rows, attempt):
    """Shadow counts are arena-bound, so a suite can need more cases of a count than its open task slots can supply
    (v5: libero_10 needed 4 more with 2 shadow lights, and only full living-room/study cells could give them). Drop
    that many extended cases of a surplus count from tasks able to supply the needed one, by a seeded choice among
    them; the fill then refills those slots with the needed count. Pool cases never move."""
    swapped = []
    for suite in gates.SUITES:
        have = [r for r in rows if r["suite"] == suite]
        task_open = dict(world.cells[("light", suite)])
        sh_want = collections.Counter(world.quota("cat:light_shadow_lights", suite))
        for r in have:
            task_open[r["task"]] -= 1
            sh_want[r["rec"]["light_shadow_lights"]] -= 1
        shadows = {}
        for t in task_open:
            base = world.base[t]["problem"].lower()
            shadows[t] = arena_shadows(world, arena_file(base), base)
        for need in sorted(sh_want):
            supply = sum(n for t, n in task_open.items() if n > 0 and need in shadows[t])
            deficit = sh_want[need] - supply
            if deficit <= 0:
                continue
            donors = sorted(
                (
                    r
                    for r in have
                    if r["source"] == "extended"
                    and need in shadows[r["task"]]
                    and r["rec"]["light_shadow_lights"] != need
                    and sh_want[r["rec"]["light_shadow_lights"]] <= 0
                ),
                key=lambda r: r["bddl_rel"],
            )
            order = rng_of("light-swap", suite, need, attempt).permutation(len(donors))
            gone = {donors[i]["bddl_rel"] for i in order[:deficit]}
            swapped += sorted(Path(g).stem for g in gone)
            # a dropped file's name is never given to another file (its case may sit in a copy-check input)
            world.excl["retired"] += sorted((r["task"], r["bddl_rel"]) for r in have if r["bddl_rel"] in gone)
            rows = [r for r in rows if r["bddl_rel"] not in gone]
            have = [r for r in have if r["bddl_rel"] not in gone]
    return rows, swapped


def light_classes():
    """Arena module -> the registered light-rig classes (each names one shipped scenes/lights/*.xml)."""
    out = collections.defaultdict(list)
    for f in sorted((LIB / "envs/problems").glob("libero_*_manipulation.py")):
        out[f.stem] = [
            n for n in re.findall(r"^class (\w+)\(", f.read_text(), re.MULTILINE) if "light_sync" in n.lower()
        ]
    return out


def light_fill(world, out, attempt, suite, pool, rows, stats):
    have = [r for r in rows if r["suite"] == suite]
    task_want = dict(world.cells[("light", suite)])
    bin_want = collections.Counter(world.quota("bin:light_change", suite))
    sh_want = collections.Counter(world.quota("cat:light_shadow_lights", suite))
    for r in have:
        task_want[r["task"]] -= 1
        bin_want[var_value(world, "light", r["rec"])] -= 1
        sh_want[r["rec"]["light_shadow_lights"]] -= 1
    chosen_rels = {r["bddl_rel"] for r in rows}
    new = []

    def fits(b, sh):
        return bin_want[b] > 0 and sh_want[sh] > 0

    cands = [
        p
        for p in pool
        if p["task"].startswith(suite + "/")
        and p["rel"] not in chosen_rels
        and p["rel"] not in world.excl["pool_files"]
        and not is_barred(world, p["task"], p["cls"])
    ]
    g = rng_of("light-pool-fill", suite, attempt)
    g.shuffle(cands)
    for p in cands:  # pool first
        if task_want[p["task"]] > 0 and fits(p["bin"], p["rec"]["light_shadow_lights"]):
            task_want[p["task"]] -= 1
            bin_want[p["bin"]] -= 1
            sh_want[p["rec"]["light_shadow_lights"]] -= 1
            new.append(file_row("light", p["task"], p["rel"], "pool", attempt, p["rec"]))
            stats["pool fill"] += 1
    classes = light_classes()
    used = collections.defaultdict(set)  # task -> light classes its pool files or chosen cases use
    for p in pool:
        used[p["task"]].add(p["cls"].lower())
    for r in rows + new:
        if r["suite"] == suite:
            path = out / r["bddl_rel"] if (out / r["bddl_rel"]).exists() else LIB / r["bddl_rel"]
            used[r["task"]].add(world.ctx.bddl(path)["problem"].lower())
    taken = taken_indices(world, [r for r in rows if r["suite"] == suite])
    n_ext = collections.Counter()
    mags = {}

    def magnitude(base, c):
        if (base, c) not in mags:
            base_xml = world.ctx.xml(world.classes[base]["scene_xml"])
            m = gates.light_magnitude(world.ctx.xml(world.classes[c.lower()]["scene_xml"]), base_xml)
            mags[(base, c)] = (bin_label(m["light_change"], world.specs["light_change"]), m)
        return mags[(base, c)]

    # Shadow-light counts are arena-bound (a kitchen rig has 0 or 3, a living-room rig 0 or 2), so a greedy fill can
    # spend the only tasks able to supply a count on another one. supply[sh] = open slots of tasks that can supply sh;
    # each pick prefers the count whose want is largest against its supply (v5: 24 libero_10 slots stayed empty).
    opts_of, supply = {}, collections.Counter()
    for task in task_want:
        base = world.base[task]["problem"].lower()
        opts_of[task] = [
            c for c in classes[arena_file(base)] if c.lower() not in used[task] and not is_barred(world, task, c)
        ]
        if task_want[task] > 0:
            for sh in {magnitude(base, c)[1]["light_shadow_lights"] for c in opts_of[task]}:
                supply[sh] += task_want[task]
    for task in sorted(task_want, key=lambda t: rng_of("light-order", t, attempt).random()):
        base = world.base[task]["problem"].lower()
        options = opts_of[task]
        shadows = {magnitude(base, c)[1]["light_shadow_lights"] for c in options}
        for _ in range(max(0, task_want[task])):
            r = rng_of("light-ext", task, n_ext[task], attempt)
            best, best_key = None, None
            for c in options:
                b, m = magnitude(base, c)
                sh = m["light_shadow_lights"]
                key = (fits(b, sh), sh_want[sh] / max(supply[sh], 1), bin_want[b] * sh_want[sh], r.random())
                if best_key is None or key > best_key:
                    best, best_key = c, key
            for sh in shadows:
                supply[sh] -= 1
            if best is None or best_key is None or not best_key[0]:
                stats["light slot left empty: no rig fits a bin and shadow count under quota"] += 1
                continue
            options.remove(best)
            used[task].add(best.lower())
            b, m = mags[(base, best)]
            bin_want[b] -= 1
            sh_want[m["light_shadow_lights"]] -= 1
            stem = task.split("/", 1)[1]
            idx = next_ext_index(world, task, n_ext, taken)
            rel = f"bddl_files/{suite}/{stem}_light_{idx}.bddl"
            assert not (LIB / rel).exists(), rel
            text = (LIB / "bddl_files" / f"{task}.bddl").read_text()
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_text(re.sub(r"\(problem\s+[^\s)]+\)", f"(problem {best})", text, count=1))
            rec = file_record(world, "light", task, out / rel)
            new.append(
                file_row(
                    "light",
                    task,
                    rel,
                    "extended",
                    attempt,
                    rec,
                    parent=f"bddl_files/{task}.bddl + class {best}",
                    slot=f"light|{task}|ext{idx}",
                )
            )
            stats["extended"] += 1
    return new


def light_pool_trimmed(world, attempt, pool):
    """The first draw's pool choice (v1-v3): the largest pool set within test's bin shares plus the R5 bound."""
    test = world.ref["test_distributions"]["bin:light_change"]
    t_share = {b: n / sum(test.values()) for b, n in test.items()}
    excess = {b: world.ref["bin_upper_excess"][f"bin:light_change|{b}"] for b in test}
    by_sb = collections.defaultdict(list)
    for p in pool:
        by_sb[(p["task"].split("/")[0], p["bin"])].append(p)
    cap = {}
    for s in gates.SUITES:
        for b, q in world.quota("bin:light_change", s).items():
            cap[(s, b)] = min(q, len(by_sb[(s, b)]))
    cap_b = collections.Counter()
    for (_s, b), n in cap.items():
        cap_b[b] += n
    total = sum(cap_b.values())
    while True:  # largest N whose per-bin share stays within test's share plus the R5 bound in every bin
        lim = {b: min(cap_b[b], math.floor((t_share[b] + excess[b]) * total)) for b in test}
        if sum(lim.values()) >= total:
            break
        total -= 1
    target_b = dict(lim)
    while sum(target_b.values()) > total:  # drop from the bin furthest above test's share
        b = max(target_b, key=lambda k: (target_b[k] / total - t_share[k], k))
        target_b[b] -= 1
    target = {}
    for b in test:
        parts = {s: cap[(s, b)] for s in gates.SUITES}
        target.update(
            {(s, b): n for s, n in gates.largest_remainder(parts, target_b[b]).items()} if any(parts.values()) else {}
        )
    shadow_want = collections.Counter()
    for s in gates.SUITES:
        for k, q in world.quota("cat:light_shadow_lights", s).items():
            shadow_want[(s, k)] += q
    task_want = {t: q for s in gates.SUITES for t, q in world.cells[("light", s)].items()}
    chosen = []
    for (s, b), n in sorted(target.items()):
        cands = list(by_sb[(s, b)])
        g = rng_of("light", s, b, attempt)
        g.shuffle(cands)
        for _ in range(n):
            # greedy: the shadow category and task furthest below their quota first
            cands.sort(key=lambda p: (-shadow_want[(s, p["rec"]["light_shadow_lights"])], -task_want[p["task"]]))
            p = cands.pop(0)
            shadow_want[(s, p["rec"]["light_shadow_lights"])] -= 1
            task_want[p["task"]] -= 1
            chosen.append(p)
    return chosen


def file_row(factor, task, rel, source, attempt, rec, parent=None, preflight=None, slot=None, seed=None):
    suite = task.split("/")[0]
    return {
        "slot": slot or f"{factor}|{task}|{Path(rel).stem}",
        "factor": factor,
        "suite": suite,
        "task": task,
        "case_name": Path(rel).stem,
        "source": source,
        "attempt": attempt,
        "seed": seed if seed is not None else seed_of(slot or rel, attempt),
        "bddl_rel": rel,
        "robot": 0,
        "row": 0,
        "parent": parent,
        "preflight": preflight or [],
        "rec": rec,
    }


# ---------- background: pool, then shipped classes of the same arena on new tasks (no new XML or class) ----------


def arena_file(problem):
    """The problems/*.py module of a base problem class: its name in lower case."""
    return problem.lower()


def background_classes():
    """Arena -> [(class name as written, kind)] of the shipped background classes (no light rig, no base style)."""
    out = collections.defaultdict(list)
    for f in sorted((LIB / "envs/problems").glob("libero_*_manipulation.py")):
        for name in re.findall(r"^class (\w+)\(", f.read_text(), re.MULTILINE):
            low = name.lower()
            if low == f.stem or "light_sync" in low or "base_style" in low or low.startswith("libero_coffee"):
                continue
            out[f.stem].append((name, "tb" if TB_CLASS.search(name) else "table"))
    return out


def class_family(world, cls_name):
    cls = world.classes[cls_name.lower()]
    if cls.get("scene_xml"):
        world.fetch_xml(cls["scene_xml"])
        tex = up.texture_files(world.ctx.xml(cls["scene_xml"]))
        surface = tex.get("tex-table") or cls.get("floor_style") or ""
    else:
        surface = cls.get("floor_style") or ""
    return up.texture_family(surface)


def predicted_family(world, cls_name):
    """Family before fetching the XML: the floor style of a floor class, else the texture named after the class's
    last "table_" (the gate's family is read from the XML once chosen; the build reports how often they agree)."""
    cls = world.classes[cls_name.lower()]
    if not cls.get("scene_xml"):
        return up.texture_family(cls.get("floor_style") or "")
    rest = cls_name.rsplit("table_", 1)[-1]
    rest = re.split(r"_Wall|_bg_", rest)[0]
    return up.texture_family(rest)


def kept_rows(world, out, factor, suite):
    """Cases of the previous draw that the copy check passed, kept as they were (same file, slot and seed)."""
    rows = []
    for k in world.keep.get(factor, []):
        if k["suite"] != suite:
            continue
        rel = k["bddl"]["relpath"]
        path = Path(rel)
        if k["source"] in ("extended", "writer"):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(world.prev_dir / rel, out / rel)
            path = out / rel
        rec = file_record(world, factor, k["task"], path)
        for key in ("language_type", "writer"):  # set by the draw that made the case, not derived from its file
            if key in k["magnitude"]:
                rec[key] = k["magnitude"][key]
        seed = int(k["seed"]["value"], 16)
        rows.append(
            file_row(
                factor,
                k["task"],
                rel,
                k["source"],
                k["seed"]["attempt"],
                rec,
                parent=k.get("parent"),
                preflight=list(k.get("preflight_needed", [])),
                slot=k["seed"]["slot"],
                seed=seed,
            )
        )
    return rows


def next_ext_index(world, task, n_ext, taken):
    """The next extended-file number of a task that no kept or refused file of an earlier draw holds."""
    while True:
        idx = EXT_INDEX + n_ext[task]
        n_ext[task] += 1
        if (task, idx) not in taken:
            return idx


def taken_indices(world, kept):
    out = set()
    for task, rel in [(r["task"], r["bddl_rel"]) for r in kept] + [tuple(x) for x in world.excl["retired"]]:
        m = re.search(r"(\d+)\.bddl$", rel)
        if m and int(m.group(1)) >= EXT_INDEX:
            out.add((task, int(m.group(1))))
    return out


def background_cases(world, out, attempt):
    pool = pool_records(world, "background", ["table", "tb"])
    for p in pool:
        p["kind"], p["family"] = p["rec"]["background_kind"], p["rec"]["background_family"]
        p["cls"] = world.ctx.bddl(LIB / p["rel"])["problem"].lower()
    classes = background_classes()
    rows, stats = [], collections.Counter()
    for suite in gates.SUITES:
        kind_want = world.quota("cat:background_kind", suite)
        fam_want = world.quota("cat:background_family", suite)
        task_want = dict(world.cells[("background", suite)])
        kept = kept_rows(world, out, "background", suite)
        used = collections.defaultdict(set)  # task -> classes already used by a chosen or unused file
        for p in pool:
            used[p["task"]].add(p["cls"])
        for k in kept:
            task_want[k["task"]] -= 1
            kind_want[k["rec"]["background_kind"]] -= 1
            fam_want[k["rec"]["background_family"]] = fam_want.get(k["rec"]["background_family"], 0) - 1
            used[k["task"]].add(
                world.ctx.bddl(out / k["bddl_rel"] if k["source"] == "extended" else LIB / k["bddl_rel"])[
                    "problem"
                ].lower()
            )
            stats[f"kept {k['source']}"] += 1
        rows += kept
        taken = taken_indices(world, kept)
        kept_rels = {k["bddl_rel"] for k in kept}
        cands = [
            p
            for p in pool
            if p["task"].startswith(suite + "/")
            and p["rel"] not in world.excl["pool_files"]
            and p["rel"] not in kept_rels
            and not is_barred(world, p["task"], p["cls"])
        ]
        g = rng_of("background", suite, attempt)
        g.shuffle(cands)
        for p in sorted(cands, key=lambda p: -fam_want.get(p["family"], 0)):
            if task_want[p["task"]] > 0 and kind_want.get(p["kind"], 0) > 0 and fam_want.get(p["family"], 0) > 0:
                task_want[p["task"]] -= 1
                kind_want[p["kind"]] -= 1
                fam_want[p["family"]] -= 1
                rows.append(file_row("background", p["task"], p["rel"], "pool", attempt, p["rec"]))
                stats["pool"] += 1
        # extended: a shipped class of the task's arena, on a task that has no file with it
        family_cache = {}
        n_ext = collections.Counter()
        for task in sorted(task_want):
            arena = arena_file(world.base[task]["problem"])
            options = [
                (c, k) for c, k in classes[arena] if c.lower() not in used[task] and not is_barred(world, task, c)
            ]
            for _ in range(task_want[task]):
                r = rng_of("background-ext", task, n_ext[task], attempt)

                def score(ck, r=r, fam_want=fam_want, kind_want=kind_want):
                    c, k = ck
                    fam = predicted_family(world, c)
                    f_ok, k_ok = fam_want.get(fam, 0) > 0, kind_want.get(k, 0) > 0
                    return (f_ok and k_ok, k_ok, fam_want.get(fam, 0), r.random())

                g.shuffle(options)
                best = max(options, key=score)
                options.remove(best)
                cls_name, kind = best
                fam = family_cache.setdefault(cls_name, class_family(world, cls_name))
                fam_want[fam] = fam_want.get(fam, 0) - 1
                kind_want[kind] = kind_want.get(kind, 0) - 1
                stem = task.split("/", 1)[1]
                idx = next_ext_index(world, task, n_ext, taken)
                rel = f"bddl_files/{suite}/{stem}_{kind}_{idx}.bddl"
                assert not (LIB / rel).exists(), rel
                text = (LIB / "bddl_files" / f"{task}.bddl").read_text()
                new = re.sub(r"\(problem\s+[^\s)]+\)", f"(problem {cls_name})", text, count=1)
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_text(new)
                rec = file_record(world, "background", task, out / rel)
                rows.append(
                    file_row(
                        "background",
                        task,
                        rel,
                        "extended",
                        attempt,
                        rec,
                        parent=f"bddl_files/{task}.bddl + class {cls_name}",
                        slot=f"background|{task}|ext{idx}",
                    )
                )
                stats["extended"] += 1
                stats["family_predicted_right"] += predicted_family(world, cls_name) == rec["background_family"]
    return rows, dict(stats)


# ---------- layout: pool, then the authors' files extended (more distractors, larger shifts) ----------


def regions_of(text):
    return {m.group(1): (m.group(2), [float(v) for v in m.group(3).split()]) for m in REGION_RX.finditer(text)}


def workspace_of(text):
    targets = collections.Counter(t for t, _ in regions_of(text).values())
    return targets.most_common(1)[0][0]


def boxes_clear(box, others, clearance):
    x0, y0, x1, y1 = box
    for a0, b0, a1, b1 in others:
        if x0 - clearance < a1 and a0 < x1 + clearance and y0 - clearance < b1 and b0 < y1 + clearance:
            return False
    return True


def insert_block(text, key, lines):
    """Append lines inside the (key ...) block, before its closing parenthesis."""
    blk = up.sexpr_block(text, key)
    i = text.find(blk) + len(blk) - 1
    return text[:i] + "".join(f"{ln}\n" for ln in lines) + text[i:]


def authors_add_points(world, task):
    key = ("add_points", task.split("/")[0], workspace_of((LIB / "bddl_files" / f"{task}.bddl").read_text()))
    if key not in world.cache:
        world.cache[key] = _authors_add_points(world, task)
    return world.cache[key]


def _authors_add_points(world, task):
    """Add-object region centres the authors used in the unused _add_ files of every task of this suite that shares
    the task's workspace (one task alone may have too few files)."""
    suite = task.split("/")[0]
    ws = workspace_of((LIB / "bddl_files" / f"{task}.bddl").read_text())
    pts = []
    for (tag, t), rels in world.unused.items():
        if tag != "add" or not t.startswith(suite + "/"):
            continue
        if workspace_of((LIB / "bddl_files" / f"{t}.bddl").read_text()) != ws:
            continue
        for rel in rels:
            for name, (_, v) in regions_of((LIB / rel).read_text()).items():
                if name.startswith("add_object_region"):
                    pts.append(((v[0] + v[2]) / 2, (v[1] + v[3]) / 2))
    return pts


def authors_floor_zone(world, suite):
    if ("floor_zone", suite) not in world.cache:
        world.cache[("floor_zone", suite)] = _authors_floor_zone(world, suite)
    return world.cache[("floor_zone", suite)]


def _authors_floor_zone(world, suite):
    """Floor arena: the box spanned by every region of the suite's base and unused layout files."""
    boxes = []
    for t in world.tasks:
        if not t.startswith(suite + "/"):
            continue
        rels = [f"bddl_files/{t}.bddl"] + world.unused.get(("add", t), []) + world.unused.get(("level", t), [])
        for rel in rels:
            boxes += [v for _, v in regions_of((LIB / rel).read_text()).values()]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def excluded_type(category):
    """An excluded category, or a variant of one (boxed_ink_cartridge__3 of boxed_ink_cartridge)."""
    return category.split("__")[0] in EXCLUDED_ADD_TYPES


def box_gap(a, b):
    """Distance (m) between two axis-aligned boxes [x0, y0, x1, y1]; 0 when they touch or overlap."""
    return math.hypot(max(b[0] - a[2], a[0] - b[2], 0.0), max(b[1] - a[3], a[1] - b[3], 0.0))


def fixture_discs(text, ws, regs):
    """(x, y, footprint radius) of every fixture placed on a workspace region."""
    init = up.sexpr_block(text, ":init")
    out = []
    for name, cat in fixtures_of(text).items():
        m = re.search(rf"\(On {name} {ws}_(\w+)\)", init)
        if m and m.group(1) in regs:
            b = regs[m.group(1)][1]
            out.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, fixture_radius(cat)))
    return out


def distractor_file(world, task, parent_rel, k_add, types, r, clearance, gap=None):
    """Parent file plus k_add distractors at points of the authors' add area. gap (m), when given: each point also
    keeps that far from every workspace region and earlier point, and from a fixture's centre at least its footprint
    radius + 3 cm (candidate redraws, after layout preflight v15)."""
    text = (LIB / parent_rel).read_text()
    ws = workspace_of(text)
    regs = regions_of(text)
    boxes = [v for _, v in regs.values()]
    ws_boxes = [v for t, v in regs.values() if t == ws]
    discs = fixture_discs(text, ws, regs) if gap is not None else []
    pts = authors_add_points(world, task)
    if len(pts) < MIN_ADD_POINTS:
        return None, "the authors placed no distractor for this task"
    xs, ys = zip(*pts, strict=True)
    lo, hi = (min(xs), min(ys)), (max(xs), max(ys))
    objs = up.parse_bddl(LIB / parent_rel)["objects"]
    names = {o for o, _ in objs}
    # one instance per added category: a category already in the scene would be declared on a second line, which the
    # fork's loader reads as a new dict entry and loses <type>_1 (preflight: 26 build failures, KeyError '<type>_1')
    present = {typ for _, typ in objs}
    types = [t for t in types if t not in present and not excluded_type(t)]
    if len(types) < k_add:
        return None, "too few categories absent from the scene"
    nxt = 1 + max([int(m) for n in regs for m in re.findall(r"^add_object_region_(\d+)$", n)] + [0])
    reg_lines, obj_lines, init_lines = [], [], []
    for j, typ in enumerate(types[:k_add]):
        for _ in range(500):
            x, y = r.uniform(lo[0], hi[0]), r.uniform(lo[1], hi[1])
            box = (x - 5e-7, y - 5e-7, x + 5e-7, y + 5e-7)
            far = gap is None or (
                all(box_gap(box, b) >= gap for b in ws_boxes)
                and all(math.hypot(x - fx, y - fy) >= max(gap, rad + 0.03) for fx, fy, rad in discs)
            )
            if boxes_clear(box, boxes, clearance) and far:
                break
        else:
            return None, "no clear point in the authors' distractor area"
        boxes.append(box)
        ws_boxes.append(box)
        idx = nxt + j
        inst = f"{typ}_1"
        assert inst not in names, inst  # the categories above are absent from the scene
        names.add(inst)
        reg_lines += [
            f"      (add_object_region_{idx}",
            f"          (:target {ws})",
            "          (:ranges (",
            f"              ({box[0]!r} {box[1]!r} {box[2]!r} {box[3]!r})",
            "            )",
            "          )",
            "          (:yaw_rotation (",
            "              (0.0 0.0)",
            "            )",
            "          )",
            "      )",
        ]
        obj_lines.append(f"    {inst} - {typ}")
        init_lines.append(f"    (On {inst} {ws}_add_object_region_{idx})")
    text = insert_block(text, ":regions", reg_lines)
    text = insert_block(text, ":objects", obj_lines)
    return insert_block(text, ":init", init_lines), None


def fixtures_of(text):
    """Fixture name -> category, from the (:fixtures ...) block (none when the block is absent)."""
    if "(:fixtures" not in text:
        return {}
    blk = up.sexpr_block(text, ":fixtures")
    return {n: t for names, t in re.findall(r"^\s*([^()\n]+?)\s+-\s+(\S+)\s*$", blk, re.M) for n in names.split()}


_RADIUS = {}


def _quat_mat(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _frame(node):
    pos = np.array([float(v) for v in node.get("pos", "0 0 0").split()])
    return pos, _quat_mat([float(v) for v in node.get("quat", "1 0 0 0").split()])


def fixture_radius(category):
    """Horizontal radius (m) of a fixture's collision footprint about its origin, from its asset XML: the farthest
    corner of its box collision geoms (group other than 1), and the farthest edge of its cylinder, sphere and capsule
    ones, through every body's and geom's position and rotation. Mesh parts are not counted (every fixture of the
    draw has box collisions)."""
    if category not in _RADIUS:
        path = next((LIB / "assets").rglob(f"{category}.xml"), None)
        assert path is not None, f"no asset XML for fixture {category}"
        best = 0.0
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)

        def walk(node, pos, rot):
            nonlocal best
            for child in node:
                if child.tag == "body":
                    p, m = _frame(child)
                    walk(child, pos + rot @ p, rot @ m)
                elif child.tag == "geom" and child.get("group") != "1" and child.get("contype") != "0":
                    kind = child.get("type", "sphere")
                    size = [float(v) for v in child.get("size", "0").split()]
                    p, m = _frame(child)
                    centre, grot = pos + rot @ p, rot @ m
                    if kind == "box":
                        pts = centre + (corners * np.array(size[:3])) @ grot.T
                        best = max(best, float(np.max(np.hypot(pts[:, 0], pts[:, 1]))))
                    elif kind in ("cylinder", "sphere", "capsule"):
                        reach = size[0] + (size[1] if kind == "capsule" and len(size) > 1 else 0.0)
                        best = max(best, float(math.hypot(centre[0], centre[1])) + reach)
                else:
                    walk(child, pos, rot)

        walk(ET.parse(path).getroot().find("worldbody"), np.zeros(3), np.eye(3))
        assert best > 0, f"no collision geom in {path}"
        _RADIUS[category] = best
    return _RADIUS[category]


def footprint_depths(text, ws, boxes):
    """(fixture region, other workspace region) -> how far the fixture's footprint disc reaches into the other's box
    (two fixtures: into its disc), in m; positive is an overlap. boxes: region -> [x0, y0, x1, y1]."""
    init = up.sexpr_block(text, ":init")
    radius = {}
    for name, cat in fixtures_of(text).items():
        m = re.search(rf"\(On {name} {ws}_(\w+)\)", init)
        if m and m.group(1) in boxes:
            radius[m.group(1)] = fixture_radius(cat)
    out = {}
    for f, rf in radius.items():
        fx, fy = (boxes[f][0] + boxes[f][2]) / 2, (boxes[f][1] + boxes[f][3]) / 2
        for o, b in boxes.items():
            if o == f:
                continue
            if o in radius:
                d = math.hypot(fx - (b[0] + b[2]) / 2, fy - (b[1] + b[3]) / 2) - radius[o]
            else:
                d = math.hypot(max(b[0] - fx, 0.0, fx - b[2]), max(b[1] - fy, 0.0, fy - b[3]))
            out[(f, o)] = rf - d
    return out


def corner_reach(box, base):
    """Farthest corner (m, xy) of a region box from the robot base."""
    return max(math.hypot(x - base[0], y - base[1]) for x in (box[0], box[2]) for y in (box[1], box[3]))


def displacement_file(world, task, shift_lo, shift_hi, r, gap=None, reach=False):
    """Base file with one spawn region moved by a shift in (shift_lo, shift_hi] m, the others by at most 2 cm.
    Candidate redraws (after layout preflight v15) add: reach, every corner of a moved region within REACH_XY of the
    robot base (or no farther than in the base file); gap (m), a moved region no nearer another workspace region than
    gap, or than in the base file when that was nearer."""
    text = (LIB / "bddl_files" / f"{task}.bddl").read_text()
    regs = regions_of(text)
    ws = workspace_of(text)
    init_blk, goal_blk = up.sexpr_block(text, ":init"), up.sexpr_block(text, ":goal")
    movable = [n for n, (t, _) in regs.items() if t == ws and f"{ws}_{n}" in init_blk and f"{ws}_{n}" not in goal_blk]
    if not movable:
        return None, "no movable spawn region"
    if ws in TABLE_HALF:
        hx, hy = TABLE_HALF[ws]
        zone = (-hx + EDGE_MARGIN, -hy + EDGE_MARGIN, hx - EDGE_MARGIN, hy - EDGE_MARGIN)
    else:  # floor: the area the authors' own floor files span
        zone = authors_floor_zone(world, task.split("/")[0])
    base_overlap = {(a, b) for a in regs for b in regs if a < b and not boxes_clear(regs[a][1], [regs[b][1]], 0.0)}
    on_ws = {n for n, (t, _) in regs.items() if t == ws}
    base_depth = footprint_depths(text, ws, {n: regs[n][1] for n in on_ws})
    for _ in range(2000):
        big = movable[r.integers(len(movable))]
        new = {}
        for n in movable:
            d = r.uniform(shift_lo, shift_hi) if n == big else r.uniform(0, min(SMALL_SHIFT, shift_lo))
            th = r.uniform(0, 2 * math.pi)
            x0, y0, x1, y1 = regs[n][1]
            dx, dy = d * math.cos(th), d * math.sin(th)
            new[n] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        allb = {n: (new.get(n) or v) for n, (_, v) in regs.items()}
        inside = all(zone[0] <= b[0] and b[2] <= zone[2] and zone[1] <= b[1] and b[3] <= zone[3] for b in new.values())
        clear = all(
            (a, b) in base_overlap or boxes_clear(allb[a], [allb[b]], 0.0)
            for a in allb
            for b in allb
            if a < b and (a in new or b in new)
        )
        # a moved fixture must not sit under another object's footprint, nor reach deeper into one than in the base
        # file (the region boxes above are 1-2 cm, a stove is 19 cm wide; preflight smoke 3's moved stove)
        under = any(
            d > max(0.0, base_depth[pair])
            for pair, d in footprint_depths(text, ws, {n: allb[n] for n in on_ws}).items()
            if pair[0] in new or pair[1] in new
        )
        base_xy = ROBOT_BASE_XY.get(ws) if reach else None
        reach_ok = base_xy is None or all(
            corner_reach(b, base_xy) <= max(REACH_XY, corner_reach(regs[n][1], base_xy)) for n, b in new.items()
        )
        gap_ok = gap is None or all(
            box_gap(allb[a], allb[b]) >= min(gap, box_gap(regs[a][1], regs[b][1]))
            for a in on_ws
            for b in on_ws
            if a < b and (a in new or b in new)
        )
        if inside and clear and not under and reach_ok and gap_ok:
            break
    else:
        return None, "no placement inside the table without a new overlap or a fixture over an object"
    for n, b in new.items():
        old = re.search(rf"\({n}\s*\(:target\s+\w+\)\s*\(:ranges\s*\(\s*\(([^)]*)\)", text)
        assert old is not None, n  # regions_of found it in the same text
        text = text[: old.start(1)] + " ".join(repr(round(v, 6)) for v in b) + text[old.end(1) :]
    return text, None


def layout_cases(world, out, attempt):
    pool = pool_records(world, "layout", ["add", "level"])
    for p in pool:
        p["bin"] = var_value(world, "layout", p["rec"])
    # clearance of a new distractor: the smallest the authors left between an added point and another region
    clear = []
    for p in pool:
        if p["rec"]["layout_kind"] != "distractor":
            continue
        regs = regions_of((LIB / p["rel"]).read_text())
        for n, (_, v) in regs.items():
            if n.startswith("add_object_region"):
                others = [w for m, (_, w) in regs.items() if m != n]
                cx, cy = (v[0] + v[2]) / 2, (v[1] + v[3]) / 2
                clear.append(min(max(w[0] - cx, cx - w[2], w[1] - cy, cy - w[3], 0.0) for w in others))
    clearance = float(np.percentile(clear, 5)) if clear else 0.05
    test_types = world.ref["test_distributions"]["cat:distractor_type"]
    type_share = {t: n / sum(test_types.values()) for t, n in test_types.items()}
    type_count = collections.Counter()
    rows, stats = [], collections.Counter()
    clearance_m = round(clearance, 4)
    disp_spec = world.specs["displacement"]
    for suite in gates.SUITES:
        bin_want = world.quota("bin:layout_magnitude", suite)
        task_want = dict(world.cells[("layout", suite)])
        kept = kept_rows(world, out, "layout", suite)
        for k in kept:
            task_want[k["task"]] -= 1
            bin_want[var_value(world, "layout", k["rec"])] -= 1
            type_count.update(k["rec"]["layout_added_types"])
            stats[f"kept {k['source']}"] += 1
        rows += kept
        taken = taken_indices(world, kept)
        kept_rels = {k["bddl_rel"] for k in kept}
        cands = [
            p
            for p in pool
            if p["task"].startswith(suite + "/")
            and p["rel"] not in world.excl["pool_files"]
            and p["rel"] not in kept_rels
        ]
        g = rng_of("layout", suite, attempt)
        g.shuffle(cands)
        for p in cands:
            if task_want[p["task"]] > 0 and bin_want.get(p["bin"], 0) > 0:
                task_want[p["task"]] -= 1
                bin_want[p["bin"]] -= 1
                type_count.update(p["rec"]["layout_added_types"])
                rows.append(file_row("layout", p["task"], p["rel"], "pool", attempt, p["rec"]))
                stats["pool"] += 1
        n_ext = collections.Counter()
        for task in sorted(task_want, key=lambda t: rng_of("layout-order", t, attempt).random()):
            for _ in range(task_want[task]):
                stem = task.split("/", 1)[1]
                while (task, EXT_INDEX + n_ext[task]) in taken:
                    n_ext[task] += 1
                idx = EXT_INDEX + n_ext[task]
                r = rng_of("layout-ext", task, idx, attempt)
                order = sorted(bin_want, key=lambda b: (-bin_want[b], r.random()))
                text = None
                for b in order:
                    if bin_want[b] <= 0:
                        break
                    kind, lab = b.split(":", 1)
                    if kind == "distractor":
                        k = int(float(lab.lstrip("=")))
                        parents = [
                            (q["rec"]["layout_added"], q["rel"])
                            for q in pool
                            if q["task"] == task
                            and q["rec"]["layout_kind"] == "distractor"
                            and q["rec"]["layout_added"] < k
                        ]
                        k0, parent = max(parents) if parents else (0, f"bddl_files/{task}.bddl")
                        tot = sum(type_count.values()) + (k - k0)
                        types = sorted(type_share, key=lambda t: (type_count[t] - type_share[t] * tot, r.random()))
                        text, why = distractor_file(world, task, parent, k - k0, types, r, clearance)
                        tag = "_add_"
                    else:
                        lo_b, hi_b = bin_bounds(disp_spec, lab)
                        text, why = displacement_file(world, task, lo_b / 100 + EDGE_EPS, hi_b / 100 - EDGE_EPS, r)
                        parent = f"bddl_files/{task}.bddl"
                        tag = "_moved_level9_sample" if suite == "libero_goal" else "_level9_sample"
                    if text is not None:
                        break
                    stats[f"skip {kind}: {why}"] += 1
                if text is None:
                    stats["unfilled"] += 1
                    continue
                n_ext[task] += 1
                rel = f"bddl_files/{suite}/{stem}{tag}{idx}.bddl"
                assert not (LIB / rel).exists(), rel
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_text(text)
                rec = file_record(world, "layout", task, out / rel)
                got = var_value(world, "layout", rec)
                bin_want[got] = bin_want.get(got, 0) - 1
                type_count.update(rec["layout_added_types"])
                rows.append(
                    file_row(
                        "layout",
                        task,
                        rel,
                        "extended",
                        attempt,
                        rec,
                        parent=parent,
                        preflight=["init state: a new placement must be sampled and settled in the simulator"],
                        slot=f"layout|{task}|ext{idx}",
                    )
                )
                stats["extended"] += 1
                stats[f"extended {rec['layout_kind']}"] += 1
    return rows, {**stats, "clearance_m": clearance_m}


def bin_bounds(spec, label):
    """(lo, hi] of an edges-bin label such as 'b2:(3.957,8.814]', at full precision from the spec."""
    i = int(label[1])
    edges = [spec["min"], *spec["edges"], spec["max"]]
    return edges[i], edges[i + 1]


# ---------- validity (text and geometry only) ----------


def load_parser():
    spec = importlib.util.spec_from_file_location("libero_bddl_utils", LIB / "envs/bddl_utils.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.robosuite_parse_problem


def validity(row, path, parse):
    """The authors' parser reads the file, every declared object is placed by :init, the problem class exists."""
    issues = []
    try:
        p = parse(str(path))
    except Exception as e:  # noqa: BLE001 - any parser failure is the finding
        return [f"parse: {type(e).__name__}: {e}"]
    if p["problem_name"] not in {c for c in load_classes_lower()}:
        issues.append(f"problem class {p['problem_name']} not shipped")
    placed = {s[1] for s in p["initial_state"] if s and s[0] == "on"}
    for insts in p["objects"].values():
        for o in insts:
            if o not in placed and not any(o in s for s in p["initial_state"]):
                issues.append(f"object {o} not placed")
    return issues


_CLASSES = None


def load_classes_lower():
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = set(up.load_problem_classes(REPO)) | {
            f.stem for f in (LIB / "envs/problems").glob("libero_*_manipulation.py")
        }
    return _CLASSES


# ---------- init files ----------


class _NumpyOnly(pickle.Unpickler):
    """The init files are torch zips of one pickled numpy array (the authors' shipped files); this unpickler builds
    numpy arrays only and refuses any other global, so no code from the file can run."""

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):  # protocol-2 pickles carry array bytes through it
            import codecs

            return codecs.encode
        if module.startswith("numpy") and name in ("_reconstruct", "ndarray", "dtype", "scalar"):
            mod = {"numpy.core.multiarray": "numpy._core.multiarray"}.get(module, module)
            return getattr(__import__(mod, fromlist=[name]), name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def init_rows(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        arr = _NumpyOnly(io.BytesIO(z.read(name))).load()
    return int(np.asarray(arr).reshape(-1, np.asarray(arr).shape[-1]).shape[0])


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- roster and files tree ----------


def instruction_of(case_name, base_stem, bddl_lang, base_lang):
    """The repo's grab_language_from_filename on the case name (benchmark/__init__.py): the training instruction
    followed by the words the file name encodes (view, init state, noise, light, table, add, level)."""
    stem = base_stem
    if "_language_" in case_name:  # grab_language_from_filename reads a language case's instruction from its BDDL
        return (
            {
                "as_shipped": bddl_lang,
                "bddl": bddl_lang,
                "repaired": bddl_lang,
                "difference": "none",
                "encoded_suffix": "",
                "suffix_after_training_instruction": "",
            },
            " ".join(
                (stem[stem.find("SCENE") + (8 if "SCENE10" in stem else 7) :] if stem[0].isupper() else stem).split("_")
            ),
        )
    lang = " ".join(
        (
            case_name[case_name.find("SCENE") + (8 if "SCENE10" in case_name else 7) :]
            if stem[0].isupper()
            else case_name
        ).split("_")
    )
    task_instr = " ".join(
        (stem[stem.find("SCENE") + (8 if "SCENE10" in stem else 7) :] if stem[0].isupper() else stem).split("_")
    )
    suffix = lang[len(task_instr) :].strip() if lang.startswith(task_instr) else ""
    return (
        {
            "as_shipped": lang,
            "bddl": bddl_lang,
            "repaired": task_instr if suffix else lang,
            "difference": "encoded_suffix" if suffix else "none",
            "encoded_suffix": suffix,
            "suffix_after_training_instruction": suffix,
        },
        task_instr,
    )


def roster_row(world, row, out, counter):
    task, suite = row["task"], row["suite"]
    stem = task.split("/", 1)[1]
    factor = row["factor"]
    bddl_path = (out / row["bddl_rel"]) if (out / row["bddl_rel"]).exists() else LIB / row["bddl_rel"]
    case_bddl = world.ctx.bddl(bddl_path)
    if factor == "layout":
        bank_rel = f"init_files/libero_newobj/{suite}/{row['case_name']}.pruned_init"
    else:
        bank_rel = f"init_files/{task}.pruned_init"
    bank = LIB / bank_rel
    banked = LAYOUT_INITS.get(bank_rel) if factor == "layout" and row["source"] == "extended" else None
    instr, task_instr = instruction_of(row["case_name"], stem, case_bddl["language"], world.base[task]["language"])
    return {
        "key": f"{suite}/{row['case_name']}",
        "suite": suite,
        "case_name": row["case_name"],
        "task": task,
        "axis": FACTOR_AXIS[factor],
        "difficulty": None,
        "bddl": {"relpath": row["bddl_rel"], "sha256": sha256_file(bddl_path)},
        "initial_state": {
            "bank_relpath": bank_rel,
            "bank_sha256": banked[0] if banked else (sha256_file(bank) if bank.exists() else None),
            "robot_variant": f"MountedPanda{row['robot']}" if row["robot"] else None,
            "robot_variant_index": row["robot"],
            "row": row["row"],
        },
        "harness": {"episodes": 1, "max_steps": HARNESS_MAX_STEPS[suite], "wait_steps": WAIT_STEPS},
        "instruction": instr,
        "task_instruction": task_instr,
        "task_instruction_bddl": world.base[task]["language"],
        "classification": {"id": counter, "origin": ORIGIN},
        "training_relation": {
            "instruction_as_shipped_in_training_set": factor != "language" and instr["encoded_suffix"] == "",
            "instruction_repaired_in_training_set": factor != "language",
            "scene_is_the_vanilla_task": factor in ("camera", "robot", "noise"),
            "task_in_training_set": True,
        },
        "source": row["source"],
        "seed": {
            "value": f"{row['seed']:016x}",
            "rule": f"sha256('{SALT}:<slot>:<attempt>')[:16]",
            "slot": row["slot"],
            "attempt": row["attempt"],
        },
        "magnitude": row["rec"],
        "preflight_needed": [] if banked else row.get("preflight", []),
        "parent": row.get("parent"),
    }


# ---------- blind gate: gates.py's own functions against the reference aggregates (no copy refusal) ----------


STRUCTURAL = {  # gates a short language factor fails by construction (writer rounds still open): reported only
    "factor": "language short (writer rounds open)",
    "suite": "language short (writer rounds open)",
    "task": "language short (writer rounds open)",
    "bin:language_edit": "language short (writer rounds open)",
    "bin:language_jaccard_dist": "language short (writer rounds open)",
}


def blind_gate(world, recs):
    ref = world.ref
    want = {k: collections.Counter(v) for k, v in ref["test_distributions"].items()}
    want["task"] = collections.Counter(ref["test_task_cases"])
    fails: list = []
    report: dict = {"tv": {}, "bin_excess": {}}
    lang_quota = sum(sum(t.values()) for (f, _), t in world.cells.items() if f == "language")
    short = sum(1 for r in recs if r["axis"] == "language") < lang_quota
    structural = STRUCTURAL if short else {}
    report["language_short"] = short
    got = gates.distributions(recs, world.specs)
    cells = cell_check(world, recs)
    exact = not any(v["diff"] for v in cells.values())
    for name, bound in sorted(ref["tv_bounds"].items()):
        t = gates.tv(got.get(name, collections.Counter()), want[name])
        # Suite, task and factor bounds are the largest-remainder rounding, so "the set must hit its cell
        # quotas exactly"; the stored bound is rounded to 5 decimals (factor 0.00072 for an exact 0.000724)
        ok = t <= bound + gates.TOL or (name in ("factor", "suite", "task") and exact)
        report["tv"][name] = {"tv": round(t, 5), "bound": bound, "pass": ok, "structural": structural.get(name)}
        if not ok and name not in structural:
            fails.append(f"tv: {name} {t:.4f} > {bound:.4f}")
    got_fb = gates.factor_bin_counts(recs, world.specs)
    for name, cnt in want.items():
        if not name.startswith("bin:") or name.split(":", 1)[1] in [f"{m}" for m in gates.MAGNITUDES["language"]]:
            continue
        pt, ps = gates.shares(cnt), gates.shares(got_fb.get(name, collections.Counter()))
        for b, share in pt.items():
            bound = ref["bin_upper_excess"].get(f"{name}|{b}", 0.0)
            ex = ps.get(b, 0.0) - share
            report["bin_excess"][f"{name}|{b}"] = {"excess": round(ex, 5), "bound": bound}
            if ex > bound + gates.TOL:
                fails.append(f"bin: {name} {b} +{ex:.4f} > {bound:.4f} (R5)")
        extra = set(ps) - set(pt)
        if extra:
            fails.append(f"bin: {name} has bins test lacks: {sorted(extra)}")
    oor = collections.Counter()
    for r in recs:
        for mag in gates.MAGNITUDES.get(r["axis"], ()):
            g = r["layout_kind"] if r["axis"] == "layout" else mag
            rng = ref["ranges"][g]
            if not rng["min"] - gates.TOL <= r[mag] <= rng["max"] + gates.TOL:
                oor[g] += 1
    if oor:
        fails.append(f"range: {dict(oor)}")
    bad = [r["case_id"] for r in recs if r.get("source") not in gates.SOURCES[r["axis"]]]
    if bad:
        fails.append(f"source: {len(bad)} cases")
    ids = [r["case_id"] for r in recs]
    if len(ids) != len(set(ids)):
        fails.append("ids: duplicate case_id")
    report["cells"] = cells
    for k, v in report["cells"].items():
        if v["diff"] and not (short and k.split("|")[0] == "language"):
            fails.append(f"cells: {k} off its quota by {v['diff']}")
    return fails, report


def cell_check(world, recs):
    have = collections.Counter((r["axis"], r["suite"], r["task"]) for r in recs)
    out = {}
    for (f, s), tasks in sorted(world.cells.items()):
        d = sum(abs(have[(f, s, t)] - q) for t, q in tasks.items())
        out[f"{f}|{s}"] = {"quota": sum(tasks.values()), "built": sum(have[(f, s, t)] for t in tasks), "diff": d}
    return out


# ---------- copy refusals (the blind gate's check against test) ----------


def load_exclusions(path):
    excl = json.loads(path.read_text()) if path else {}
    return {
        "slots": dict(excl.get("slots", {})),
        "pool_files": sorted(excl.get("pool_files", [])),
        "bg_pairs": sorted(map(tuple, excl.get("bg_pairs", []))),
        "retired": sorted(map(tuple, excl.get("retired", []))),
        "texts": sorted(map(tuple, excl.get("texts", []))),  # (task, normalised text) of refused writer cases
    }


def add_refusals(excl, refused, prev_roster):
    """A refused parametric case moves its slot to the next attempt seed; a refused pool file is never used again; a
    refused extended background bars its (task, class) pair. The refused list names cases by key or by
    classification:<id>, both read from the previous roster."""
    rows = [json.loads(line) for line in prev_roster.read_text().splitlines()]
    by = {r["key"]: r for r in rows} | {f"classification:{r['classification']['id']}": r for r in rows}
    slots, pool, pairs = dict(excl["slots"]), set(excl["pool_files"]), set(excl["bg_pairs"])
    retired, texts = set(excl["retired"]), set(excl["texts"])
    for item in refused:
        r = by[item["case_id"]]
        if r["source"] == "parametric":
            slots[r["seed"]["slot"]] = r["seed"]["attempt"] + 1
        elif r["source"] == "pool":
            pool.add(r["bddl"]["relpath"])
            if r["axis"] in (FACTOR_AXIS["background"], FACTOR_AXIS["light"]):  # its scene on its task is barred too
                problem = re.search(r"\(problem\s+([^\s)]+)\)", (LIB / r["bddl"]["relpath"]).read_text())
                assert problem is not None, r["bddl"]["relpath"]
                pairs.add((r["task"], problem.group(1).lower()))
        elif r["axis"] == FACTOR_AXIS["layout"] and r["source"] == "extended":
            retired.add((r["task"], r["bddl"]["relpath"]))  # its slot is redrawn under a new name and seed
        elif r["axis"] in (FACTOR_AXIS["background"], FACTOR_AXIS["light"]):
            pairs.add((r["task"], r["parent"].rsplit("class ", 1)[1].lower()))
            retired.add((r["task"], r["bddl"]["relpath"]))  # its name is never given to another file
        elif r["axis"] == FACTOR_AXIS["language"] and r["source"] == "writer":
            texts.add((r["task"], lang.norm(r["instruction"]["bddl"])))
            retired.add((r["task"], r["bddl"]["relpath"]))
        else:
            raise ValueError(f"no redraw rule for a refused {r['axis']} {r['source']} case")
    return {
        "slots": slots,
        "pool_files": sorted(pool),
        "bg_pairs": sorted(pairs),
        "retired": sorted(retired),
        "texts": sorted(texts),
    }


def keep_from(prev_roster, refused):
    """factor -> rows of the previous roster that the copy check passed (light, background, layout keep their files;
    camera, robot and noise are redrawn from their seeds, refused slots by --bump)."""
    rows = [json.loads(line) for line in prev_roster.read_text().splitlines()]
    gone = {x["case_id"] for x in refused}
    keep = collections.defaultdict(list)
    for r in rows:
        if r["key"] in gone or f"classification:{r['classification']['id']}" in gone:
            continue
        factor = gates.AXES[r["axis"]]
        if factor in ("background", "layout", "light", "language"):
            keep[factor].append(r)
    return dict(keep)


def layout_inits(pre):
    """bank relpath -> (sha256, local file) of the PASS cases of a layout preflight copy; refuses a file whose bytes
    differ from the manifest or a PASS row the manifest lacks."""
    manifest = json.loads((pre / "manifest.json").read_text())
    out = {}
    for line in (pre / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["verdict"] != "PASS":
            continue
        rel = r["init_relpath"]
        assert manifest.get(rel) == r["init_sha256"], f"preflight manifest lacks or differs on {rel}"
        assert sha256_file(pre / rel) == r["init_sha256"], f"local copy of {rel} differs from the manifest"
        out[rel] = (r["init_sha256"], pre / rel)
    return out


def redraw_inputs(excl, prev_roster, refused_path, bar_texts):
    """A redraw's inputs from the previous roster: the exclusions with its refusals and barred texts added, the cases
    kept by factor, their directory, its (task, language type) counts and its rows. Without a previous roster, a
    first draw: the exclusions as given and nothing kept."""
    keep, prev_dir, lang_cells, prev_rows = {}, None, None, []
    if prev_roster:  # keep every case of the previous draw that its copy check passed
        refused = json.loads(refused_path.read_text())["refused"] if refused_path else []
        excl = add_refusals(excl, refused, prev_roster)
        keep, prev_dir = keep_from(prev_roster, refused), prev_roster.parent
        prev_rows = [json.loads(line) for line in prev_roster.read_text().splitlines()]
        lang_cells = collections.Counter(
            (r["task"], r["magnitude"]["language_type"]) for r in prev_rows if r["axis"] == FACTOR_AXIS["language"]
        )
        # draw v14's first build ran with these lines nested under --bar-texts and kept nothing: a redraw that keeps
        # no file-backed case is refused here instead
        assert sum(map(len, keep.values())), "a redraw keeps no case of the previous roster"
    if bar_texts:
        bars = {(t, lang.norm(x)) for t, x in json.loads(bar_texts.read_text())}
        excl["texts"] = sorted(set(map(tuple, excl["texts"])) | bars)
    return excl, keep, prev_dir, lang_cells, prev_rows


# ---------- main ----------


def build(out, attempt, excl, keep=None, prev_dir=None, lang_cells=None, relax_bins=False, pins=None):
    bump = excl["slots"]
    if out.exists():
        shutil.rmtree(out / "bddl_files", ignore_errors=True)
        shutil.rmtree(out / "init_files", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    world = World(out)
    world.excl = excl
    world.keep, world.prev_dir = keep or {}, prev_dir
    world.lang_cells = lang_cells
    world.relax_bins = relax_bins
    world.pins = pins
    stats = {}
    rows = camera_cases(world, attempt, bump) + robot_cases(world, attempt, bump) + noise_cases(world, attempt, bump)
    light, stats["light"] = light_cases(world, out, attempt)
    bg, stats["background"] = background_cases(world, out, attempt)
    lay, stats["layout"] = layout_cases(world, out, attempt)
    helpers = types.SimpleNamespace(
        file_record=file_record,
        bin_label=bin_label,
        rng_of=rng_of,
        kept_rows=kept_rows,
        taken_indices=taken_indices,
        next_ext_index=next_ext_index,
        file_row=file_row,
    )
    language, stats["language"], world.writer_slots = lang.language_cases(world, out, attempt, helpers)
    rows += light + bg + lay + language
    stats["pool_files_out_of_test_range"] = dict(world.cache.get("out_of_range_pool", {}))
    parse = load_parser()
    nrows = {t: init_rows(LIB / "init_files" / f"{t}.pruned_init") for t in world.tasks}
    recs = []
    for row in rows:
        if "rec" not in row:
            gate_row = {
                "case_id": f"{row['suite']}/{row['case_name']}",
                "axis": FACTOR_AXIS[row["factor"]],
                "suite": row["suite"],
                "task": row["task"],
                "case_name": row["case_name"],
                "bddl": row["bddl_rel"],
                "source": row["source"],
            }
            row["rec"], _ = gates.case_record(gate_row, world.ctx, bddl_root=LIB)
        row["rec"]["source"] = row["source"]
        if row["row"] >= nrows[row["task"]]:
            row.setdefault("preflight", []).append(f"init row {row['row']} >= {nrows[row['task']]} rows")
        path = out / row["bddl_rel"] if (out / row["bddl_rel"]).exists() else LIB / row["bddl_rel"]
        issues = validity(row, path, parse)
        if issues:
            row.setdefault("preflight", []).extend(f"validity: {i}" for i in issues)
        recs.append(row["rec"])
    fails, report = blind_gate(world, recs)
    return world, rows, stats, fails, report, nrows


def write_tree(world, rows, out):
    """bddl_files/<suite>/ with every base BDDL beside its variants, the pool files, init_files/ as relpaths say."""
    for t in world.tasks:
        for rel in (f"bddl_files/{t}.bddl", f"init_files/{t}.pruned_init"):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(LIB / rel, out / rel)
    for row in rows:
        if row["source"] == "pool":
            shutil.copyfile(LIB / row["bddl_rel"], out / row["bddl_rel"])
            if row["factor"] == "layout":
                rel = f"init_files/libero_newobj/{row['suite']}/{row['case_name']}.pruned_init"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(LIB / rel, out / rel)
        elif row["factor"] == "layout":  # an extended case: its init file is the preflight's, when it passed
            rel = f"init_files/libero_newobj/{row['suite']}/{row['case_name']}.pruned_init"
            if rel in LAYOUT_INITS:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(LAYOUT_INITS[rel][1], out / rel)


def sacrificial(args):
    """The sacrificial language batch: ~300 writer cases for a base pi0.5 behaviour check, kept
    apart from the set in their own roster; their names (language 7001-8999) are retired."""
    world = World(args.out)
    if args.sacrificial_slots:
        examples = [p for p in lang.pool_cases(world, file_record, bin_label) if p["ok"]]
        slots = lang.sacrificial_slots(world, rng_of, examples)
        args.sacrificial_slots.write_text("".join(json.dumps(x) + "\n" for x in slots))
        print(json.dumps({"sacrificial_slots": len(slots), "by_type": collections.Counter(x["type"] for x in slots)}))
        return 0
    helpers = types.SimpleNamespace(file_record=file_record, bin_label=bin_label, file_row=file_row, rng_of=rng_of)
    args.out.mkdir(parents=True, exist_ok=True)
    retired, needs = set(), []
    if args.prev_roster:  # a redraw: keep the passed cases in place, replace the refused ones
        prev_dir = args.prev_roster.parent
        prev = [json.loads(line) for line in args.prev_roster.read_text().splitlines()]
        refused = frozenset(x["case_id"] for x in json.loads(args.refused.read_text())["refused"])
        retired = set(map(tuple, json.loads((prev_dir / "retired.json").read_text())))
        bars = {(t, lang.norm(x)) for t, x in json.loads(args.bar_texts.read_text())} if args.bar_texts else set()
        examples = [p for p in lang.pool_cases(world, file_record, bin_label) if p["ok"]]
        design = lang.sacrificial_slots(world, rng_of, examples)
        rows, stats, needs = lang.sacrificial_redraw(
            world,
            args.out,
            helpers,
            prev,
            prev_dir,
            refused,
            args.sacrificial_extra,
            design,
            retired,
            bars,
            examples,
            json.loads(args.sacrificial_add.read_text()) if args.sacrificial_add else (),
        )
    else:
        rows, stats = lang.sacrificial_cases(world, args.out, helpers)
    (args.out / "sacrificial-requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in needs))
    write_tree(world, rows, args.out)
    roster = [roster_row(world, r, args.out, i) for i, r in enumerate(rows)]
    (args.out / "sacrificial-cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roster))
    retired = sorted(retired | {(r["task"], r["bddl"]["relpath"]) for r in roster})
    (args.out / "retired.json").write_text(json.dumps(retired, indent=1) + "\n")
    print(json.dumps({"cases": len(roster), "stats": stats}))
    return 0


def layout_candidates(args):
    """K seeded candidate layouts for each failed slot of a layout preflight: same task, kind and
    magnitude bin as the failed case, rules a-c, the reach and gap guards of displacement_file and distractor_file
    (widest gap of GAP_LADDER first). Writes --out as a preflight input: cases.jsonl (roster rows) + their BDDLs, and
    candidates.json (case key -> failed case, rank, seed attempt, gap). A candidate's number is the failed case's
    number x 100 + its rank; round n holds ranks (n - 1) * K + 1 .. n * K, seed attempt = the failed case's + rank."""
    world = World(args.out)
    prev = [json.loads(line) for line in args.prev_roster.read_text().splitlines()]
    failed = set(args.layout_candidates.read_text().split())
    by_key = {r["key"]: r for r in prev}
    assert failed <= set(by_key), f"failed cases missing from the roster: {sorted(failed - set(by_key))[:5]}"
    test_types = world.ref["test_distributions"]["cat:distractor_type"]
    share = {t: n / sum(test_types.values()) for t, n in test_types.items()}
    type_count = collections.Counter(
        t
        for r in prev
        if r["axis"] == FACTOR_AXIS["layout"] and r["key"] not in failed
        for t in r["magnitude"].get("layout_added_types", [])
    )
    pool = [p for p in pool_records(world, "layout", ["add"]) if p["rec"]["layout_kind"] == "distractor"]
    disp_spec = world.specs["displacement"]
    parse = load_parser()
    barred_types = json.loads(args.bar_types.read_text()) if args.bar_types else {}
    rows, meta, stats = [], {}, collections.Counter()
    for key in sorted(failed):
        old = by_key[key]
        task, suite, mag = old["task"], old["suite"], old["magnitude"]
        label = var_value(world, "layout", mag)
        kind, lab = label.split(":", 1)
        assert kind == mag["layout_kind"], key
        stem = task.split("/", 1)[1]
        m = re.search(r"(\d+)$", old["case_name"])
        assert m is not None, key  # every extended layout case ends in its number
        num = int(m.group(1))
        slot, attempt0 = old["seed"]["slot"], old["seed"]["attempt"]
        for rank in range((args.round - 1) * args.k + 1, args.round * args.k + 1):
            attempt = attempt0 + rank
            seed = seed_of(slot, attempt)
            r = np.random.default_rng(seed)
            text = parent = None
            for gap in GAP_LADDER:
                if kind == "distractor":
                    k = int(float(lab.lstrip("=")))
                    ok = [
                        (q["rec"]["layout_added"], q["rel"])
                        for q in pool
                        if q["task"] == task
                        and q["rec"]["layout_added"] < k
                        and not any(
                            excluded_type(t) or t in barred_types.get(key, ()) for t in q["rec"]["layout_added_types"]
                        )
                    ]
                    top = max((k0 for k0, _ in ok), default=0)
                    choices = sorted(rel for k0, rel in ok if k0 == top) or [f"bddl_files/{task}.bddl"]
                    parent = choices[int(r.integers(len(choices)))]
                    tot = sum(type_count.values()) + k - top
                    types = sorted(share, key=lambda t: (type_count[t] - share[t] * tot, r.random()))
                    types = [t for t in types if t not in barred_types.get(key, ())]
                    if args.rotate_types:  # each rank of the round leads with a different category
                        turn = (rank - 1) % args.k
                        types = types[turn:] + types[:turn]
                    text, why = distractor_file(world, task, parent, k - top, types, r, 0.0, gap=gap)
                    tag = "_add_"
                else:
                    lo_b, hi_b = bin_bounds(disp_spec, lab)
                    parent = f"bddl_files/{task}.bddl"
                    text, why = displacement_file(
                        world, task, lo_b / 100 + EDGE_EPS, hi_b / 100 - EDGE_EPS, r, gap=gap, reach=True
                    )
                    tag = "_moved_level9_sample" if suite == "libero_goal" else "_level9_sample"
                if text is not None:
                    break
                stats[f"gap {gap} m refused: {why}"] += 1
            if text is None:
                stats["no candidate at any gap"] += 1
                continue
            rel = f"bddl_files/{suite}/{stem}{tag}{num * 100 + rank}.bddl"
            assert not (LIB / rel).exists(), rel
            (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
            (args.out / rel).write_text(text)
            rec = file_record(world, "layout", task, args.out / rel)
            assert var_value(world, "layout", rec) == label, (rel, var_value(world, "layout", rec), label)
            issues = validity(None, args.out / rel, parse)
            assert not issues, (rel, issues)
            if rank == (args.round - 1) * args.k + 1:  # the type balance counts each slot's first candidate
                type_count.update(rec["layout_added_types"])
            row = file_row(
                "layout",
                task,
                rel,
                "extended",
                attempt,
                rec,
                parent=parent,
                preflight=["init state: a new placement must be sampled and settled in the simulator"],
                slot=slot,
                seed=seed,
            )
            rows.append(row)
            meta[f"{suite}/{Path(rel).stem}"] = {"replaces": key, "rank": rank, "attempt": attempt, "gap_m": gap}
            stats[f"{kind} gap {gap}"] += 1
    roster = [roster_row(world, r, args.out, i) for i, r in enumerate(rows)]
    (args.out / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roster))
    (args.out / "candidates.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"slots": len(failed), "candidates": len(roster), "stats": dict(sorted(stats.items()))}))
    return 0 if len(roster) == len(failed) * args.k else 1


def relax_cells(path):
    """--relax-cells: {(task, language type): how many cases may fall outside the bins (None: any)}."""
    return {(task, rtype): cap for task, rtype, cap in json.loads(path.read_text())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--bump", type=Path, help="copy exclusions json (slots, pool_files, bg_pairs) of earlier draws")
    ap.add_argument("--refused", type=Path, help="the blind gate's refused.json on --prev-roster; adds to --bump")
    ap.add_argument("--prev-roster", type=Path, help="the previous draw's roster: its passed cases are kept")
    ap.add_argument("--sacrificial-slots", type=Path, help="write the sacrificial batch's writer requests and stop")
    ap.add_argument(
        "--relax-bins",
        action="store_true",
        help="with --prev-roster: a (task, type) whose valid outputs all fall outside its suite's open language bins "
        "takes one anyway; the bins' TV bound is still checked by the blind gate",
    )
    ap.add_argument(
        "--relax-cells",
        type=Path,
        help="JSON list of [task, language type, cap]: --relax-bins for these cells only, at most cap cases outside "
        "(null: any); draw v14c: one per refused case already outside its bins; every other case fills inside its "
        "bins or stays open",
    )
    ap.add_argument(
        "--bar-texts",
        type=Path,
        help="JSON list of [task, text]: language texts no case may use on that task (candidates the gate "
        "refused, or earlier ranks while ranking candidates); no name is retired",
    )
    ap.add_argument(
        "--layout-inits",
        type=Path,
        help="a layout preflight's local copy (results.jsonl, manifest.json, init_files/): every PASS case keeps the "
        "init file the preflight banked (sha256 checked against the manifest) and loses its preflight note",
    )
    ap.add_argument(
        "--writer-template",
        help="sha256 of the writer template whose outputs this draw may use; also refuses any writer text holding "
        "a character other than a letter, digit or space (template v4's surface form, draw v14 on)",
    )
    ap.add_argument(
        "--pin-texts",
        type=Path,
        help='JSON list of [task, text] or [task, text, "outside"]: writer outputs the gate cleared, placed in '
        'their cells before the solver (an "outside" pin outside its bins, within --relax-cells); each must pass '
        "every check and fit, or the build stops",
    )
    ap.add_argument(
        "--layout-candidates",
        type=Path,
        help="with --prev-roster: a layout preflight's failed case keys (one per line); write --k seeded candidate "
        "layouts per failed slot into --out as a preflight input and stop",
    )
    ap.add_argument("--k", type=int, default=5, help="--layout-candidates: candidates per failed slot")
    ap.add_argument("--round", type=int, default=1, help="--layout-candidates: the round (ranks after earlier rounds)")
    ap.add_argument(
        "--bar-types",
        type=Path,
        help="--layout-candidates: JSON {failed case key: [categories]} that slot's file may not hold, added or in "
        "the parent (round 2: the category every round-1 candidate of the slot failed on)",
    )
    ap.add_argument(
        "--rotate-types",
        action="store_true",
        help="--layout-candidates: rank j of a round leads with the j-th category of the type-balance order, so the "
        "round's candidates add different categories",
    )
    ap.add_argument("--sacrificial", action="store_true", help="build the sacrificial roster into --out and stop")
    ap.add_argument(
        "--sacrificial-extra",
        nargs="*",
        default=[],
        help="with --sacrificial --prev-roster: one added case per type named",
    )
    ap.add_argument(
        "--sacrificial-add",
        type=Path,
        help="with --sacrificial --prev-roster: JSON list of [task, type, n, [edit bin, Jaccard bin]], n more cases "
        "of that (task, type) appended (to double the behaviour check's sample)",
    )
    ap.add_argument("--pool-items", type=Path, help="write the clean pool rewordings as writer classify items, stop")
    ap.add_argument("--judge-items", type=Path, help="write every pool and writer text not yet judged, stop")
    args = ap.parse_args(argv)
    global WRITER_TEMPLATE  # noqa: PLW0603 - one setting for every World of the run
    WRITER_TEMPLATE = args.writer_template
    if args.layout_inits:
        LAYOUT_INITS.update(layout_inits(args.layout_inits))
    if args.pool_items or args.judge_items:
        world = World(args.out)
        fn, dst = (lang.pool_items, args.pool_items) if args.pool_items else (lang.judge_items, args.judge_items)
        items = fn(world, file_record, bin_label)
        dst.write_text("".join(json.dumps(x) + "\n" for x in items))
        print(json.dumps({"items": len(items), "file": str(dst)}))
        return 0
    if args.layout_candidates:
        return layout_candidates(args)
    if args.sacrificial_slots or args.sacrificial:
        return sacrificial(args)
    excl, keep, prev_dir, lang_cells, prev_rows = redraw_inputs(
        load_exclusions(args.bump), args.prev_roster, args.refused, args.bar_texts
    )
    pins = json.loads(args.pin_texts.read_text()) if args.pin_texts else None
    relax = relax_cells(args.relax_cells) if args.relax_cells else args.relax_bins
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "copy-exclusions.json").write_text(json.dumps(excl, indent=1, sort_keys=True) + "\n")
    log = args.out / "attempts.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    for attempt in range(args.attempt, args.attempt + args.max_attempts):
        world, rows, stats, fails, report, _ = build(args.out, attempt, excl, keep, prev_dir, lang_cells, relax, pins)
        entry = {
            "attempt": attempt,
            "cases": len(rows),
            "verdict": "PASS" if not fails else "REFUSED",
            "failures": fails,
        }
        with log.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry))
        if not fails:
            break
    else:
        print(f"stopped after {args.max_attempts} attempts")
    excl["retired"] = sorted(set(map(tuple, world.excl["retired"])))  # names this draw dropped (light swap)
    (args.out / "copy-exclusions.json").write_text(json.dumps(excl, indent=1, sort_keys=True) + "\n")
    write_tree(world, rows, args.out)
    if args.prev_roster:  # a kept case keeps its place, so its classification id stays the one the gate knows
        prev = {r["key"]: i for i, r in enumerate(prev_rows)}
        # a replacement takes the place of a refused case of the same factor, task and language type
        free, now = collections.defaultdict(list), {f"{x['suite']}/{x['case_name']}" for x in rows}
        for i, r in enumerate(prev_rows):
            if r["key"] not in now:
                free[(gates.AXES[r["axis"]], r["task"], r["magnitude"].get("language_type"))].append(i)
        order = {}
        for j, r in enumerate(rows):
            k = f"{r['suite']}/{r['case_name']}"
            spot = free.get((r["factor"], r["task"], r["rec"].get("language_type")))
            order[id(r)] = (0, prev[k]) if k in prev else (0, spot.pop(0)) if spot else (1, j)
        rows.sort(key=lambda r: order[id(r)])
    roster = [roster_row(world, r, args.out, i) for i, r in enumerate(rows)]
    built = collections.Counter((r["factor"], r["task"]) for r in rows)
    pending = [
        {"axis": FACTOR_AXIS[f], "suite": s, "task": t, "quota": q - built[(f, t)], "status": "pending"}
        for (f, s), tasks in sorted(world.cells.items())
        if f in PENDING
        for t, q in sorted(tasks.items())
        if q > built[(f, t)]
    ]
    (args.out / "writer-slots.jsonl").write_text("".join(json.dumps(x) + "\n" for x in world.writer_slots))
    with gzip.GzipFile(args.out / "cases.jsonl.gz", "wb", mtime=0) as f:  # mtime 0: same bytes on every rebuild
        f.write("".join(json.dumps(r) + "\n" for r in roster).encode())
    (args.out / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roster))
    (args.out / "pending-slots.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pending))
    task_table = []
    for s in gates.SUITES:
        for i, t in enumerate(sorted(t for t in world.tasks if t.startswith(s + "/"))):
            stem = t.split("/", 1)[1]
            task_table.append(
                {"suite": s, "task_id": i, "name": stem, "language": instruction_of(stem, stem, "", "")[1]}
            )
    (args.out / "tasks.json").write_text(json.dumps(task_table, indent=1) + "\n")
    manifest = {}
    for p in sorted((args.out / "bddl_files").rglob("*")) + sorted((args.out / "init_files").rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(args.out))] = sha256_file(p)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (args.out / "gate-blind.json").write_text(
        json.dumps({"verdict": "PASS" if not fails else "REFUSED", "failures": fails, **report}, indent=1) + "\n"
    )
    by = collections.Counter(f"{r['axis']}|{r['source']}" for r in roster)
    summary = {
        "what": "LIBERO-Plus-Plus draw (not frozen); counts and hashes only",
        "attempt": attempt,
        "cases": len(roster),
        "by_factor_source": dict(sorted(by.items())),
        "pending": {
            FACTOR_AXIS[f]: sum(int(q["quota"]) for q in pending if q["axis"] == FACTOR_AXIS[f]) for f in PENDING
        },
        "preflight_needed": sum(1 for r in roster if r["preflight_needed"]),
        "noise_new_start_row": sum(1 for r in roster if r["axis"] == "Sensor Noise"),
        "stats": stats,
        "blind_gate": {
            "verdict": "PASS" if not fails else "REFUSED",
            "failures": fails,
            "structural": {k: v for k, v in report["tv"].items() if v["structural"]},
        },
        "sha256": {n: sha256_file(args.out / n) for n in ("cases.jsonl.gz", "tasks.json", "manifest.json")},
        "files": len(manifest),
    }
    (args.out / "build-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("cases", "by_factor_source", "pending", "preflight_needed")}))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
