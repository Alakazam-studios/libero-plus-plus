# ABOUTME: Language cases of LIBERO-Plus-Plus (rules R3/R4): the authors' clean unused rewordings first, then the
# ABOUTME: DeepSeek writer's, within test's cells and language bins; writer slots, prompt examples, sacrificial batch.
import collections
import json
import re
import shutil
from pathlib import Path

import gates
import language_gates as lg
import paths
import unused_pool as up

WRITER = paths.WRITER_DIR
TEST_CLEAN = WRITER / "test-clean-stems.json"  # the gate's list: train-clean and > 0.2 from every test rewording
CANDIDATES = WRITER / "candidates.jsonl"  # every writer output so far, all rounds
VERDICTS = WRITER / "verdicts.jsonl"  # validity judge on pool and writer texts
TRAIN_TEXT = paths.POOL_DIR / "lang_train"
AUTHORS_TASKS = paths.POOL_DIR / "hf/tasks.jsonl"

TYPES = lg.TYPES  # the gate's fixed rule (language_gates.rewording_type), applied alike to test, pool and writer
# Test's language type mix, an aggregate read by the gate (of the 1,537 test language cases, by the rule above).
TYPE_SHARE = {"common_sense": 0.377, "reasoning_chain": 0.107, "distraction": 0.193, "paraphrase": 0.323}
# Order in which the types change the text more (word overlap), to pair a type with a bin target of that size.
TYPE_RANK = ("paraphrase", "reasoning_chain", "distraction", "common_sense")
N_EXAMPLES = 12  # prompt examples per (type, task): 4 up to template v4, 5 in v5-v6, 8 in v7, 12 from v8
N_PER_REQUEST = 4  # rewordings asked per writer call and per wanted case
SACRIFICIAL_N = 300
DISTANCE_WEIGHT = 1e-4  # per bin step in the --relax-bins pass: 10 bin steps x 100 open cases stay below one case
MAX_ASK = 40  # rewordings per call at most: 1,500 max_tokens hold about 50; a longer ask is cut and parses to nothing
SACRIFICIAL_ASK = 3  # rewordings asked per sacrificial case; the first that passes the checks is used
SACRIFICIAL_INDEX = 7001  # sacrificial files: their own number range, below the extended range, above the authors'
LANG_RE = re.compile(r"\(:language\s+[^)]*\)")


def norm(text):
    return up.norm_text(text)


def bins_of(world, bin_label, text, base):
    m = gates.language_magnitude(text, base)
    eb = bin_label(m["language_edit"], world.specs["language_edit"])
    jb = bin_label(m["language_jaccard_dist"], world.specs["language_jaccard_dist"])
    return m, eb, jb


def in_range(world, m):
    r = world.ref["ranges"]
    return all(
        r[k]["min"] - gates.TOL <= m[k] <= r[k]["max"] + gates.TOL for k in ("language_edit", "language_jaccard_dist")
    )


def bin_bounds(spec, label):
    lo, hi = (float(x) for x in re.findall(r"[-\d.]+", label.split(":", 1)[1])[:2])
    return lo, hi


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def training_corpus():
    corpus = {json.loads(line)["task"] for line in AUTHORS_TASKS.read_text().splitlines() if line.strip()}
    for strings in up.load_training_text(TRAIN_TEXT).values():
        corpus |= strings
    return corpus


def train_clean(texts, corpus):
    """R3: neither exact nor near (normalised Levenshtein <= 0.2) any training string."""
    if not texts:
        return []
    exact, best, _ = up.language_overlap(texts, corpus)
    return [not e and b > up.NEAR_RATIO for e, b in zip(exact, best, strict=True)]


def verdicts():
    """(norm base instruction, norm text) -> judge verdict (True valid)."""
    return {(norm(v["instruction"]), norm(v["text"])): v["valid"] for v in load_jsonl(VERDICTS)}


def pool_cases(world, file_record, bin_label):
    """The gate's 247 clean rewordings, with their magnitudes; out-of-range files dropped (test's range)."""
    clean = set(json.loads(TEST_CLEAN.read_text()))
    out = []
    for task in world.tasks:
        for rel in world.unused.get(("language", task), []):
            if f"{task.split('/')[0]}/{Path(rel).stem}" not in clean:
                continue
            text = world.ctx.bddl(world.lib / rel)["language"]
            base = world.base[task]["language"]
            m, eb, jb = bins_of(world, bin_label, text, base)
            row = {"task": task, "rel": rel, "text": text, "m": m, "eb": eb, "jb": jb, "ok": in_range(world, m)}
            row |= {"type": lg.rewording_type(text, base), "stem": f"{task.split('/')[0]}/{Path(rel).stem}"}
            row["original"] = base
            out.append(row)
    return out


def type_quota(total):
    """TYPE_SHARE of `total` cases, largest remainder."""
    raw = {t: TYPE_SHARE[t] * total for t in TYPES}
    q = {t: int(v) for t, v in raw.items()}
    for t in sorted(TYPES, key=lambda t: raw[t] - q[t], reverse=True)[: total - sum(q.values())]:
        q[t] += 1
    return q


def typed_pairs(pairs, type_list):
    """Pair each (edit, jaccard) target with a type: both sorted by how much they change the text."""
    pairs = sorted(pairs, key=lambda p: (p[1], p[0]))
    type_list = sorted(type_list, key=TYPE_RANK.index)
    return list(zip(pairs, type_list, strict=False))


def examples_for(pool_types, task, rtype, seed_rng):
    """N_EXAMPLES clean authors' rewordings of this type, on other tasks than `task` when enough exist, by a seeded
    choice; each example is (original instruction, rewording)."""
    same = [p for p in pool_types if p["type"] == rtype]
    other = sorted((p for p in same if p["task"] != task), key=lambda p: p["stem"])
    pick_from = other if len(other) >= N_EXAMPLES else sorted(same, key=lambda p: p["stem"])
    idx = seed_rng.permutation(len(pick_from))[:N_EXAMPLES]
    return [
        {"stem": pick_from[i]["stem"], "original": pick_from[i]["original"], "text": pick_from[i]["text"]} for i in idx
    ]


def near_example(text, examples):
    if not examples:
        return False
    _, best, _ = up.language_overlap([text], [e["text"] for e in examples])
    return best[0] <= up.NEAR_RATIO


def coupled_pairs(edit_want, jac_want, rng):
    """Joint (edit bin, jaccard bin) targets that complete both marginals: bins paired in rank order (the two
    distances rise together), shuffled."""
    e = [b for b in sorted(edit_want) for _ in range(max(0, edit_want[b]))]
    j = [b for b in sorted(jac_want) for _ in range(max(0, jac_want[b]))]
    pairs = list(zip(e, j, strict=False))
    rng.shuffle(pairs)
    return pairs


def slot_request(world, task, rtype, eb, jb, n, examples, purpose):
    return {
        "purpose": purpose,
        "task": task,
        "instruction": world.base[task]["language"],
        "type": rtype,
        "edit_bin": eb,
        "jaccard_bin": jb,
        "edit": bin_bounds(world.specs["language_edit"], eb),
        "jaccard": bin_bounds(world.specs["language_jaccard_dist"], jb),
        "n": n,
        "examples": examples,
    }


def sacrificial_slots(world, rng_of, pool_types):
    """SACRIFICIAL_N writer cases for the base pi0.5 behaviour check: even over suites and the four types, tasks in
    turn, bin targets from test's per-suite bin quotas paired with the types by size. Never part of the set."""
    out = []
    per_suite = SACRIFICIAL_N // len(gates.SUITES)
    for suite in gates.SUITES:
        tasks = sorted(world.cells[("language", suite)])
        rng = rng_of("lang-sacrificial", suite)
        pairs = coupled_pairs(
            world.quota("bin:language_edit", suite), world.quota("bin:language_jaccard_dist", suite), rng
        )
        type_list = [TYPES[i % len(TYPES)] for i in range(per_suite)]
        picks = [pairs[i] for i in rng.permutation(len(pairs))[:per_suite]]
        for k, ((eb, jb), rtype) in enumerate(typed_pairs(picks, type_list)):
            task = tasks[k % len(tasks)]
            ex = examples_for(pool_types, task, rtype, rng_of("lang-examples", task, rtype))
            out.append(slot_request(world, task, rtype, eb, jb, SACRIFICIAL_ASK, ex, "sacrificial"))
    return out


def writer_candidates(world, purpose=None):
    """Writer outputs so far, of one purpose, and only those of the draw's template when it names one (draw v14 on:
    template v4; earlier templates' outputs are never placed again)."""
    template = getattr(world, "template", None)
    return [
        c
        for c in load_jsonl(CANDIDATES)
        if (purpose is None or c.get("purpose") == purpose) and (template is None or c.get("template") == template)
    ]


def writer_text_ok(world, task, text, examples):
    """A writer output a case may use, before the judge: a single :language string, not the base instruction, not a
    near-copy of one of its own prompt examples. BDDL reads ';' as a comment start, so a text holding
    one loses its closing parenthesis and the file does not parse (25 cases of draw v10's first pass)."""
    if not text or any(c in text for c in "();\n"):
        return "format"
    if getattr(world, "surface_rules", False) and any(not (ch.isalnum() or ch == " ") for ch in text):
        return "punctuation"  # template v4: the clean pool holds letters, digits and spaces only (draw v14)
    if getattr(world, "surface_rules", False) and "akita" in text.lower():
        return "akita"  # the prompt says never to write it; no clean pool text does
    if norm(text) == norm(world.base[task]["language"]):
        return "equals the base instruction"
    if near_example(text, examples):
        return "near-copy of a prompt example"
    return None


def writer_file(world, out, task, text, idx):
    suite, stem = task.split("/", 1)
    rel = f"bddl_files/{suite}/{stem}_language_{idx}.bddl"
    assert not (world.lib / rel).exists(), rel
    base = (world.lib / "bddl_files" / f"{task}.bddl").read_text()
    new, n = LANG_RE.subn(lambda _: f"(:language {text})", base, count=1)
    assert n == 1, task
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    (out / rel).write_text(new)
    assert world.ctx.bddl(out / rel)["language"] == text, rel
    return rel


def bin_steps(key, want):
    """Bin steps from a (task, edit bin, Jaccard bin, type) group to the nearest bins its suite still has open, edit
    and Jaccard added (bin labels start b<rank>); a dimension with no open bin counts 0."""
    task, eb, jb, _ = key
    suite = task.split("/")[0]
    steps = 0
    for dim, b in (("edit", eb), ("jac", jb)):
        open_ranks = [int(k[2][1:].split(":")[0]) for k in want if k[0] == dim and k[1] == suite and want[k] > 0]
        rank = int(b[1:].split(":")[0])
        steps += min((abs(rank - r) for r in open_ranks), default=0)
    return steps


def place(groups, want, dims, rng, distance=None):
    """The most writer outputs that fit every open want at once (task cell, both bins of the suite, type): an integer
    program over the groups, solved by CBC; seeded weights below 1 break ties. With `distance` (group key -> bin
    steps from the open bins), fewer steps win next, before the seeded tie. Yields (group key, output)."""
    import pulp

    keys = sorted(groups)
    prob = pulp.LpProblem("language", pulp.LpMaximize)
    x = {k: pulp.LpVariable(f"x{i}", 0, len(groups[k]), cat="Integer") for i, k in enumerate(keys)}
    if distance is None:
        tie = rng.random(len(keys)) * 1e-3
        weight = [1 + tie[i] for i in range(len(keys))]
    else:  # count first (all distance terms of the open cases stay below one case), then distance, then the tie
        tie = rng.random(len(keys)) * 1e-7
        weight = [1 - DISTANCE_WEIGHT * distance[k] + tie[i] for i, k in enumerate(keys)]
    prob += pulp.lpSum(x[k] * weight[i] for i, k in enumerate(keys))
    by_dim = collections.defaultdict(list)
    for k in keys:
        for d in dims(*k):
            by_dim[d].append(x[k])
    for d, xs in by_dim.items():
        prob += pulp.lpSum(xs) <= max(0, want[d])
    prob.solve(pulp.PULP_CBC_CMD(msg=False, threads=1))
    for k in keys:
        for c in groups[k][: int(round(x[k].value() or 0))]:
            yield k, c


class OutsideBudget:
    """How many cases each (task, language type) may place outside its suite's open bins in a redraw.

    relax True: any cell, any count (--relax-bins); a mapping (task, type) -> cap: those cells only, at most cap
    cases each (None: any count); False or empty: none.
    """

    def __init__(self, relax):
        self.relax = relax
        self.used = collections.Counter()

    def allows(self, task, rtype):
        if self.relax is True:
            return True
        cap = self.relax.get((task, rtype), 0) if self.relax else 0
        return cap is None or self.used[(task, rtype)] < cap

    def spend(self, task, rtype):
        assert self.allows(task, rtype), f"no outside-bin room left: {task} {rtype}"
        self.used[(task, rtype)] += 1


def language_cases(world, out, attempt, h):
    """Pool first (R3), then writer outputs, each case within its task cell, both language bins of its suite and
    test's type mix (TYPE_SHARE, the gate's rule). Writer outputs are placed by scarcity: each pick takes the
    (task, edit bin, Jaccard bin, type) group whose wants are least covered by the outputs still available. The
    slots still open become the next writer round's requests."""
    stats, needs, rows = collections.Counter(), [], []
    verdict = verdicts()
    corpus = training_corpus()
    pool = pool_cases(world, h.file_record, h.bin_label)
    stats["pool clean files"] = len(pool)
    stats["pool out of test's range"] = sum(1 for p in pool if not p["ok"])
    cands = writer_candidates(world, "main")
    refused_texts = set(map(tuple, world.excl.get("texts", [])))
    rounds = 1 + max((c.get("round", 0) for c in cands), default=0)
    clean = dict(zip([c["text"] for c in cands], train_clean([c["text"] for c in cands], corpus), strict=True))
    total = sum(sum(world.cells[("language", s)].values()) for s in gates.SUITES)
    want = collections.Counter()  # ("task", t) / ("edit", suite, bin) / ("jac", suite, bin) / ("type", t) -> open
    for t, n in type_quota(total).items():
        want[("type", t)] = n
    for suite in gates.SUITES:
        for t, n in world.cells[("language", suite)].items():
            want[("task", t)] = n
        for b, n in world.quota("bin:language_edit", suite).items():
            want[("edit", suite, b)] = n
        for b, n in world.quota("bin:language_jaccard_dist", suite).items():
            want[("jac", suite, b)] = n
    stats["type quota"] = type_quota(total)
    cells = getattr(world, "lang_cells", None)  # a redraw: each (task, type) keeps the previous roster's count
    for (t, rtype), n in (cells or {}).items():
        want[("tt", t, rtype)] = n
    chosen = collections.defaultdict(set)

    def dims(task, eb, jb, rtype):
        suite = task.split("/")[0]
        d = (("task", task), ("edit", suite, eb), ("jac", suite, jb), ("type", rtype))
        return d + (("tt", task, rtype),) if cells else d

    def take(task, eb, jb, rtype, text):
        if all(want[d] > 0 for d in dims(task, eb, jb, rtype)) and norm(text) not in chosen[task]:
            for d in dims(task, eb, jb, rtype):
                want[d] -= 1
            chosen[task].add(norm(text))
            return True
        return False

    def loose(task, eb, jb, rtype):
        return (("task", task), ("type", rtype), ("tt", task, rtype))

    def take_loose(task, eb, jb, rtype, text):  # --relax-bins: the bins' TV bound is left to the blind gate
        if all(want[d] > 0 for d in loose(task, eb, jb, rtype)) and norm(text) not in chosen[task]:
            for d in dims(task, eb, jb, rtype):
                want[d] -= 1
            chosen[task].add(norm(text))
            return True
        return False

    for suite in gates.SUITES:
        kept = h.kept_rows(world, out, "language", suite)
        for k in kept:
            path = out / k["bddl_rel"] if (out / k["bddl_rel"]).exists() else world.lib / k["bddl_rel"]
            text, base = world.ctx.bddl(path)["language"], world.base[k["task"]]["language"]
            _, eb, jb = bins_of(world, h.bin_label, text, base)
            label = lg.rewording_type(text, base)
            ok = take(k["task"], eb, jb, label, text)
            ok = ok or take_loose(k["task"], eb, jb, label, text)  # placed outside its bins by an earlier draw
            assert ok, k["bddl_rel"]
        rows += kept
        stats["kept"] += len(kept)
        sp = [p for p in pool if p["task"].startswith(suite + "/") and p["ok"]]
        h.rng_of("lang-pool", suite, attempt).shuffle(sp)
        for p in sp:
            v = verdict.get((norm(p["original"]), norm(p["text"])))
            if v is None:
                stats["pool awaiting the judge"] += 1
                continue
            if not v:
                stats["pool dropped: judge says another task"] += 1
                continue
            if p["rel"] in world.excl["pool_files"]:
                stats["pool refused by an earlier copy check"] += 1
                continue
            if take(p["task"], p["eb"], p["jb"], p["type"], p["text"]):
                rec = h.file_record(world, "language", p["task"], p["rel"])
                rec["language_type"] = p["type"]
                rows.append(h.file_row("language", p["task"], p["rel"], "pool", attempt, rec))
                stats["pool"] += 1
                stats[f"pool {p['type']}"] += 1
            else:
                stats["pool left out: cell, bin or type full"] += 1
    # writer outputs: checks, then groups by (task, edit bin, jaccard bin, type), each in a seeded order
    groups = collections.defaultdict(list)
    seen = set()
    for c in cands:
        base = world.base[c["task"]]["language"]
        label = lg.rewording_type(c["text"], base)
        why = writer_text_ok(world, c["task"], c["text"], c.get("examples", []))
        m, eb, jb = bins_of(world, h.bin_label, c["text"], base)
        if why is None and label != c["type"]:
            why = "type differs from the requested one"
        if why is None and not in_range(world, m):
            why = "outside test's range"
        if why is None and (c["task"], norm(c["text"])) in refused_texts:
            why = "refused by an earlier copy check"
        if why is None and not clean[c["text"]]:
            why = "near a training string"
        if why is None:
            v = verdict.get((norm(c["instruction"]), norm(c["text"])))
            why = "awaiting the judge" if v is None else (None if v else "judge says another task")
        if why is not None:
            stats[f"writer output dropped: {why}"] += 1
            continue
        if norm(c["text"]) in chosen[c["task"]]:  # the text of a kept or pool case: never counted as open supply
            stats["writer output dropped: same text as a placed case"] += 1
            continue
        if (c["task"], norm(c["text"])) in seen:
            continue
        seen.add((c["task"], norm(c["text"])))
        groups[(c["task"], eb, jb, label)].append(c)
    rng = h.rng_of("lang-writer", attempt)
    for key in sorted(groups):
        order = rng.permutation(len(groups[key]))
        groups[key] = [groups[key][i] for i in order]
    taken = h.taken_indices(world, rows)
    n_ext = collections.Counter()
    relax = getattr(world, "relax_bins", False)
    budget = OutsideBudget(relax)
    relaxed = budget.allows

    def add(best, c, outside=False):
        task, eb, jb, label = best
        suite = task.split("/")[0]
        open_bins = {  # the suite's bins still open before this case: what an outside case was asked to fill
            dim: sorted(k[2] for k in want if k[0] == dim and k[1] == suite and want[k] > 0) for dim in ("edit", "jac")
        }
        if outside:  # its suite's open bins have no room
            if not relaxed(task, label) or not take_loose(task, eb, jb, label, c["text"]):
                return
            stats["writer outside its suite's open bins"] += 1
            budget.spend(task, label)
        elif not take(task, eb, jb, label, c["text"]):
            return
        idx = h.next_ext_index(world, task, n_ext, taken)
        rel = writer_file(world, out, task, c["text"], idx)
        rec = h.file_record(world, "language", task, out / rel)
        rec["language_type"] = label
        rec["writer"] = {
            "model": c["model"],
            "provider": c["provider"],
            "template_sha256": c["template"],
            "type": c["type"],
            "target": [c["edit_bin"], c["jaccard_bin"]],
            "call": c["call"],
            "round": c.get("round", 0),
            "examples": [e["stem"] for e in c.get("examples", [])],
        }
        if outside:
            rec["writer"]["outside_bins"] = {"open_edit": open_bins["edit"], "open_jaccard": open_bins["jac"]}
        rows.append(h.file_row("language", task, rel, "writer", attempt, rec, parent=f"bddl_files/{task}.bddl"))
        stats["writer"] += 1
        stats[f"writer {label}"] += 1

    # texts the gate cleared, placed before the solver: every in-bin pin first, then the outside ones, because
    # an outside placement still counts down its measured bins and would take an in-bin pin's room. A pin marked
    # "outside" was cleared as an outside-bin placement and stays one. The same text can be a valid output of more
    # than one type (or call): each entry is tried.
    pins = getattr(world, "pins", None) or []
    found = {}
    for task, text, *_ in pins:
        found[task, text] = [
            (k, c) for k, g in groups.items() for c in g if k[0] == task and norm(c["text"]) == norm(text)
        ]
        assert found[task, text], f"pinned text is not a valid output: {task}"
    placed = set()
    for outside in (False, True):
        for task, text, *flag in pins:
            if (task, text) in placed or (flag == ["outside"] and not outside):
                continue
            before = stats["writer"]
            for key, c in found[task, text]:
                if stats["writer"] == before and (not outside or relaxed(key[0], key[3])):
                    add(key, c, outside=outside)
            if stats["writer"] > before:
                placed.add((task, text))
    for task, text, *_ in pins:
        assert (task, text) in placed, (
            f"pinned text does not fit its cell or bins: {task} {text!r}; "
            f"{[(k, {d: want[d] for d in dims(*k)}, norm(text) in chosen[task]) for k, _ in found[task, text]]}"
        )
        for key, c in found[task, text]:  # one placement per text: its other entries leave the solver's pool
            groups[key].remove(c)
        stats["writer pinned"] += 1
    picks = list(place(groups, want, dims, rng))
    for best, c in picks:
        add(best, c)
    if relax and cells:  # a redraw's (task, type) with no output inside its bins
        done = {id(c) for _, c in picks}
        rest = {k: [c for c in g if id(c) not in done] for k, g in groups.items() if relaxed(k[0], k[3])}
        rest = {k: g for k, g in rest.items() if g}
        for best, c in place(rest, want, loose, rng, {k: bin_steps(k, want) for k in rest}):
            add(best, c, outside=True)
    stats["writer outputs valid but not placed"] = sum(len(g) for g in groups.values()) - stats["writer"]
    # open slots -> next round's requests: types still wanted, spread over suites, paired with bins by size
    type_list = [t for t in TYPES for _ in range(max(0, want[("type", t)]))]
    nrng = h.rng_of("lang-needs", rounds)
    nrng.shuffle(type_list)
    pool_types = [p for p in pool if p["ok"]]
    for suite in gates.SUITES:
        tasks = world.cells[("language", suite)]
        open_slots = [t for t in sorted(tasks) for _ in range(max(0, want[("task", t)]))]
        stats["open slots"] += len(open_slots)
        nrng.shuffle(open_slots)
        ew = collections.Counter({b: want[("edit", suite, b)] for b in world.quota("bin:language_edit", suite)})
        jw = collections.Counter({b: want[("jac", suite, b)] for b in world.quota("bin:language_jaccard_dist", suite)})
        mine, type_list = type_list[: len(open_slots)], type_list[len(open_slots) :]
        group = collections.Counter()
        if cells:  # a redraw asks for the exact (task, type) each refused case leaves open
            open_tt = [(t, r) for t in sorted(tasks) for r in TYPES for _ in range(max(0, want[("tt", t, r)]))]
            for (task, rtype), (eb, jb) in zip(open_tt, coupled_pairs(ew, jw, nrng), strict=False):
                group[(task, rtype, eb, jb)] += 1
        else:
            for task, ((eb, jb), rtype) in zip(
                open_slots, typed_pairs(coupled_pairs(ew, jw, nrng), mine), strict=False
            ):
                group[(task, rtype, eb, jb)] += 1
        for (task, rtype, eb, jb), n in sorted(group.items()):
            ask = n * (N_PER_REQUEST + 2 * (rounds - 1))  # a later round asks more, so no cached prompt recurs
            seed = ("lang-examples", task, rtype) if ask <= MAX_ASK else ("lang-examples", task, rtype, rounds)
            ex = examples_for(pool_types, task, rtype, h.rng_of(*seed))  # at the cap, new examples make a new prompt
            ask = min(ask, MAX_ASK)
            req = slot_request(world, task, rtype, eb, jb, ask, ex, "main")
            req["round"] = rounds
            needs.append(req)
    return rows, dict(stats), needs


def _sacrificial_check(world, h):
    """The checks a sacrificial output passes, as one function: c -> (reason it is dropped or None, its type label)."""
    verdict, corpus = verdicts(), training_corpus()
    cands = writer_candidates(world, "sacrificial")
    clean = dict(zip([c["text"] for c in cands], train_clean([c["text"] for c in cands], corpus), strict=True))

    def check(c, barred=frozenset()):
        m, _, _ = bins_of(world, h.bin_label, c["text"], world.base[c["task"]]["language"])
        label = lg.rewording_type(c["text"], world.base[c["task"]]["language"])
        why = writer_text_ok(world, c["task"], c["text"], c.get("examples", []))
        why = why or (None if (c["task"], norm(c["text"])) not in barred else "refused by a later check")
        why = why or (None if label == c["type"] else "type differs from the requested one")
        why = why or (None if in_range(world, m) else "outside test's range")
        why = why or (None if clean[c["text"]] else "near a training string")
        v = verdict.get((norm(c["instruction"]), norm(c["text"])))
        why = why or ("awaiting the judge" if v is None else (None if v else "judge says another task"))
        return why, label

    return cands, check


def _sacrificial_row(world, out, h, c, label, idx):
    rel = writer_file(world, out, c["task"], c["text"], idx)
    rec = h.file_record(world, "language", c["task"], out / rel)
    rec["language_type"] = label
    rec["writer"] = {
        "model": c["model"],
        "provider": c["provider"],
        "template_sha256": c["template"],
        "type": c["type"],
        "target": [c["edit_bin"], c["jaccard_bin"]],
        "call": c["call"],
        "examples": [e["stem"] for e in c.get("examples", [])],
        "purpose": "sacrificial",
    }
    if "replaces" in c:
        rec["writer"]["replaces"] = c["replaces"]
    return h.file_row("language", c["task"], rel, "writer", 0, rec, parent=f"bddl_files/{c['task']}.bddl")


def sacrificial_cases(world, out, h):
    """The behaviour-check batch: per sacrificial request, the first output that passes the same checks as a set
    case (format, base, example near-copy, test's range, training text, judge). Never part of the set; numbered from
    SACRIFICIAL_INDEX, and those names are retired."""
    cands, check = _sacrificial_check(world, h)
    rows, stats, n = [], collections.Counter(), collections.Counter()
    per_call, texts = collections.Counter(c["call"] for c in cands), collections.defaultdict(set)
    for c in cands:
        texts[c["call"]].add(c["text"])
    slots_of = {k: v // len(texts[k]) for k, v in per_call.items()}  # identical requests share one cached call
    used, chosen = collections.Counter(), set()
    for c in cands:
        if used[c["call"]] >= slots_of[c["call"]] or len(rows) >= SACRIFICIAL_N or norm(c["text"]) in chosen:
            continue
        why, label = check(c)
        if why:
            stats[f"dropped: {why}"] += 1
            continue
        used[c["call"]] += 1
        chosen.add(norm(c["text"]))
        idx = SACRIFICIAL_INDEX + n[c["task"]]
        n[c["task"]] += 1
        rows.append(_sacrificial_row(world, out, h, c, label, idx))
        stats[f"cases {label}"] += 1
        stats["cases"] += 1
    return rows, dict(stats)


def sacrificial_redraw(
    world, out, h, prev, prev_dir, refused, extra, design, retired=(), bars=frozenset(), pool_types=(), add=()
):
    """A redraw of the batch after a later check refused some of its cases (prev: the previous roster; refused: its
    keys). Every other case stays as it was and in its place. Each refused case is replaced by a valid output of its
    own task and type, in its place; its text is barred and its name retired. Each type in extra adds one case,
    appended, in the suite with the fewest cases of that type. Outputs already written are used first; a (task,
    type) with none left becomes a new request asking more (n changes, so no cached prompt recurs; "replaces" names
    the case it fills). design: the batch's first-round requests, the bins and examples of an added case. add: [task,
    type, n, [edit bin, Jaccard bin]] rows: n more cases of that (task, type), appended, asked at those bins."""
    cands, check = _sacrificial_check(world, h)
    first: dict = {}
    for c in cands:
        first.setdefault((c["task"], c["type"]), c)
    placed, stats, n = [], collections.Counter(), collections.Counter()
    want, spots, chosen = collections.Counter(), collections.defaultdict(list), set()
    barred, taken, have = set(bars), collections.defaultdict(set), collections.Counter()
    target: dict = {}  # (task, type) -> the refused case's [edit bin, Jaccard bin]: a new request's target
    for task, rel in retired:  # a name retired by any earlier batch is never given again
        taken[task].add(int(Path(rel).stem.rsplit("_", 1)[1]))
    for i, r in enumerate(prev):
        task, text, rtype = r["task"], r["instruction"]["bddl"], r["magnitude"]["language_type"]
        taken[task].add(int(r["case_name"].rsplit("_", 1)[1]))
        have[(r["suite"], rtype)] += 1
        if r["key"] in refused:
            barred.add((task, norm(text)))
            target.setdefault((task, rtype), r["magnitude"]["writer"]["target"])
            want[(task, rtype)] += 1
            spots[(task, rtype)].append(i)
            stats["refused by a later check"] += 1
            continue
        rel = r["bddl"]["relpath"]
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prev_dir / rel, out / rel)
        rec = h.file_record(world, "language", task, out / rel)
        rec["language_type"], rec["writer"] = rtype, r["magnitude"]["writer"]
        chosen.add(norm(text))
        placed.append((i, h.file_row("language", task, rel, "writer", 0, rec, parent=f"bddl_files/{task}.bddl")))
        stats["kept"] += 1
    for task, rtype, k, bins in add:
        want[(task, rtype)] += k
        target.setdefault((task, rtype), bins)
        stats["added on request"] += k
    added = {}
    for rtype in extra:
        suite = min(gates.SUITES, key=lambda s, t=rtype: (have[(s, t)], s))
        have[(suite, rtype)] += 1
        want[("suite", suite, rtype)] += 1
        added[(suite, rtype)] = [d for d in design if d["task"].startswith(suite + "/") and d["type"] == rtype]
    for c in cands:
        suite, key = c["task"].split("/")[0], (c["task"], c["type"])
        sk = ("suite", suite, c["type"])
        if (want[key] <= 0 and want[sk] <= 0) or norm(c["text"]) in chosen:
            continue
        why, label = check(c, barred)
        if why:
            stats[f"dropped: {why}"] += 1
            continue
        hit = key if want[key] > 0 else sk
        want[hit] -= 1
        chosen.add(norm(c["text"]))
        while SACRIFICIAL_INDEX + n[c["task"]] in taken[c["task"]]:  # a refused case's name is never reused
            n[c["task"]] += 1
        taken[c["task"]].add(SACRIFICIAL_INDEX + n[c["task"]])
        row = _sacrificial_row(world, out, h, c, label, SACRIFICIAL_INDEX + n[c["task"]])
        pos = spots[key].pop(0) if hit == key and spots[key] else len(prev) + len(placed)
        placed.append((pos, row))
        stats[f"new {label}"] += 1
    rows = [r for _, r in sorted(placed, key=lambda x: x[0])]
    stats["cases"] = len(rows)
    stats.update(f"cases {r['rec']['language_type']}" for r in rows)
    asked = collections.defaultdict(set)
    for c in cands:
        if "replaces" in c:
            asked[c["replaces"]].add(c["call"])
    needs = []
    for k in sorted(k for k in want if want[k] > 0):
        if k[0] == "suite":
            c = added[(k[1], k[2])][0]
            task, rtype, eb, jb, ex = c["task"], c["type"], c["edit_bin"], c["jaccard_bin"], c["examples"]
        elif k in target:  # the refused case's bins; the prompt examples as for a set request
            (task, rtype), (eb, jb) = k, target[k]
            ex = examples_for(list(pool_types), task, rtype, h.rng_of("lang-examples", task, rtype))
        else:
            c = first[k]
            task, rtype, eb, jb, ex = c["task"], c["type"], c["edit_bin"], c["jaccard_bin"], c["examples"]
        tag = "|".join(k)
        ask = want[k] * (SACRIFICIAL_ASK + 2 * (len(asked[tag]) + 1))  # a new n: no cached prompt recurs
        if ask > MAX_ASK:  # at the cap, new examples per call already made make a new prompt
            ex = examples_for(list(pool_types), task, rtype, h.rng_of("lang-examples", task, rtype, len(asked[tag])))
            ask = MAX_ASK
        req = slot_request(world, task, rtype, eb, jb, ask, ex, "sacrificial")
        req["replaces"] = tag
        needs.append(req)
    stats["open requests"] = len(needs)
    return rows, dict(stats), needs


def pool_items(world, file_record, bin_label):
    """The clean pool rewordings as classify items (for the prompt examples)."""
    return [
        {
            "stem": f"{p['task'].split('/')[0]}/{Path(p['rel']).stem}",
            "task": p["task"],
            "original": world.base[p["task"]]["language"],
            "instruction": world.base[p["task"]]["language"],
            "text": p["text"],
        }
        for p in pool_cases(world, file_record, bin_label)
    ]


def judge_items(world, file_record, bin_label):
    """Every pool text, and every writer text that passes the checks that cost nothing (format, example near-copy,
    type, test's range, training text), not yet judged, once per (base instruction, text)."""
    seen = set(verdicts())
    items = [{"instruction": p["instruction"], "text": p["text"]} for p in pool_items(world, file_record, bin_label)]
    cands = writer_candidates(world)
    clean = dict(
        zip([c["text"] for c in cands], train_clean([c["text"] for c in cands], training_corpus()), strict=True)
    )
    for c in cands:
        base = world.base[c["task"]]["language"]
        m, _, _ = bins_of(world, bin_label, c["text"], base)
        ok = writer_text_ok(world, c["task"], c["text"], c.get("examples", [])) is None
        if ok and lg.rewording_type(c["text"], base) == c["type"] and in_range(world, m) and clean[c["text"]]:
            items.append({"instruction": c["instruction"], "text": c["text"]})
    out = []
    for it in items:
        k = (norm(it["instruction"]), norm(it["text"]))
        if k not in seen:
            seen.add(k)
            out.append(it)
    return out
