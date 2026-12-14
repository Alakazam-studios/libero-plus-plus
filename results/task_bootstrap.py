# ABOUTME: Reproduces the paper's 40-task bootstrap intervals from the per-case files in this folder: scores, the gain
# ABOUTME: check of Table X, the per-factor change of Table I and the results text, and the OpenVLA-OFT+ comparisons.
"""Run: OMP_NUM_THREADS=1 uv run --no-project --with numpy python results/task_bootstrap.py [--json OUT.json]

Reads only the *.jsonl.gz files beside this script. Each interval resamples the 40 LIBERO tasks with multinomial
weights (10,000 resamples, seed 20261112), keeps each task's cases together, recomputes the factor rates from the
weighted sums of successes and cases, and takes the 2.5th and 97.5th percentiles. Row 0 of the weights is all ones,
so it gives the point estimate. Two passes of a model on one set are pooled case by case (each case counts as the mean
of its two outcomes). Unit: % of cases succeeded for a score, percentage points (pt) for a difference.

- scores: one seven-axis mean, the generator re-seeded for each score.
- gain (Table X): pi0.5-Foursquare minus base pi0.5 on each set and the difference of the two gains, one draw of tasks
  for both sets and both models. Row (b) drops the near-copies: the 1,375 LIBERO-Plus-Plus cases whose case_id is also
  a LIBERO-Plus case_id (all Sensor Noise), and those LIBERO-Plus cases.
- factor change (Table I, last column, and the first paragraph of Results): LIBERO-Plus-Plus minus LIBERO-Plus per
  factor and seven-axis mean for base pi0.5, OpenVLA-OFT+ and VLADrop, one draw of tasks.
- OpenVLA-OFT+ (Results, transfer to other policies): paired differences on LIBERO-Plus-Plus; the three pairs draw from
  one generator in turn, as the paper's tool did.
Every point estimate is checked against the paper and the script refuses on any difference.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AXES = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
        "Background Textures", "Sensor Noise", "Objects Layout"]  # fmt: skip
SEED = 20261112
BOOT = 10_000
N_TASKS = 40
N_NEAR_COPIES = 1375
SETS = {"LIBERO-Plus": 10030, "LIBERO-Plus-Plus": 10000}
LP, LPP = SETS

SCORES = (  # model, set, files (one per pass), seven-axis mean in the paper (%)
    ("pi0.5-Foursquare", LP, ("pi05-foursquare-gpt-pass0-lp", "pi05-foursquare-gpt-pass1-lp"), 93.42),
    ("pi0.5-Foursquare", LPP, ("pi05-foursquare-gpt-lpp",), 93.59),
    ("base pi0.5", LP, ("pi05-base-lp",), 85.71),
    ("base pi0.5", LPP, ("pi05-base-pass0-lpp", "pi05-base-pass1-lpp"), 85.76),
)  # fmt: skip
GAIN_WANT = {LP: 7.71, LPP: 7.83, "difference": 0.12}
FACTOR_CHANGE = {  # model: (LIBERO-Plus files, LIBERO-Plus-Plus files, seven-axis change in the paper, pt)
    "base pi0.5": (("pi05-base-lp",), ("pi05-base-pass0-lpp", "pi05-base-pass1-lpp"), 0.04),
    "OpenVLA-OFT+": (("openvla-oft-base-lp",), ("openvla-oft-base-lpp",), 1.20),
    "VLADrop": (("vladrop-lp",), ("vladrop-lpp",), 0.30),
}
OFT = {
    "all four interventions": "openvla-oft-data-rewriter-lpp",
    "our training data only": "openvla-oft-data-lpp",
    "authors' checkpoint": "openvla-oft-base-lpp",
}
OFT_PAIRS = (  # a minus b, seven-axis difference in the paper (pt)
    ("all four interventions", "authors' checkpoint", 7.17),
    ("all four interventions", "our training data only", 0.62),
    ("our training data only", "authors' checkpoint", 6.55),
)


class CaseSet:
    """One benchmark's cases in case_id order, with each case's factor index and task index (tasks sorted)."""

    def __init__(self, name: str, rows: list[dict]) -> None:
        by = {r["case_id"]: r for r in rows}
        self.keys = sorted(by)
        tasks = sorted({r["task"] for r in rows})
        if len(tasks) != N_TASKS or len(self.keys) != SETS[name]:
            raise SystemExit(f"refused: {name} does not hold {SETS[name]:,} unique cases over 40 tasks")
        self.ai = np.array([AXES.index(by[k]["axis"]) for k in self.keys])
        self.ti = np.array([tasks.index(by[k]["task"]) for k in self.keys])


def read(stem: str) -> list[dict]:
    return [json.loads(line) for line in gzip.decompress((HERE / f"{stem}.jsonl.gz").read_bytes()).splitlines()]


def outcomes(stems: tuple[str, ...], cs: CaseSet) -> np.ndarray:
    passes = []
    for stem in stems:
        got = {r["case_id"]: float(bool(r["success"])) for r in read(stem)}
        if set(got) != set(cs.keys):
            raise SystemExit(f"refused: {stem} does not cover its case set once")
        passes.append(np.array([got[k] for k in cs.keys]))
    return np.mean(passes, axis=0)


def draws(rng: np.random.Generator) -> np.ndarray:
    w = rng.multinomial(N_TASKS, np.full(N_TASKS, 1 / N_TASKS), size=BOOT).astype(float)
    return np.vstack([np.ones(N_TASKS), w])


def factor_rates(y: np.ndarray, ai: np.ndarray, ti: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per resample: the 7 factor rates (%) and the case-weighted total (%)."""
    s, n = np.zeros((N_TASKS, 7)), np.zeros((N_TASKS, 7))
    np.add.at(s, (ti, ai), y)
    np.add.at(n, (ti, ai), 1)
    num, den = w @ s, w @ n
    return 100 * num / den, 100 * num.sum(1) / den.sum(1)


def bounds(v: np.ndarray) -> tuple[float, float]:
    boot = np.sort(v[1:])
    return float(boot[int(0.025 * BOOT)]), float(boot[int(0.975 * BOOT) - 1])


def refuse_unless(what: str, got: float, want: float) -> None:
    if round(got, 2) != want:
        raise SystemExit(f"refused: {what}: {got:.3f}, the paper has {want}")


def scores(sets: dict[str, CaseSet]) -> list[dict]:
    print("Scores: seven-axis mean (%), 95 % interval over the 40 tasks")
    out = []
    for model, where, stems, want in SCORES:
        cs = sets[where]
        per, _ = factor_rates(outcomes(stems, cs), cs.ai, cs.ti, draws(np.random.default_rng(SEED)))
        v = per.mean(axis=1)
        lo, hi = bounds(v)
        refuse_unless(f"{model} on {where}", float(v[0]), want)
        boot = np.sort(v[1:])
        out.append({"model": model, "set": where, "passes": len(stems), "pct": float(v[0]), "lo": lo, "hi": hi,
                    "half_width_pt": (hi - lo) / 2, "sd_pt": float(boot.std(ddof=1))})  # fmt: skip
        print(f"  {model:17s} {where:17s} {v[0]:.2f} [{lo:.2f}, {hi:.2f}]  half-width {(hi - lo) / 2:.2f} pt")
    return out


def gain(sets: dict[str, CaseSet]) -> dict:
    print("\nGain check (Table X): pi0.5-Foursquare minus base pi0.5, seven-axis mean (pt)")
    w = draws(np.random.default_rng(SEED))
    near = set(sets[LP].keys) & set(sets[LPP].keys)
    if len(near) != N_NEAR_COPIES:
        raise SystemExit(f"refused: {len(near)} case_ids are in both sets, not {N_NEAR_COPIES}")
    y = {(m, s): outcomes(stems, sets[s]) for m, s, stems, _ in SCORES}
    rows = {}
    for row, drop in (("all cases", set()), ("without near-copies", near)):
        g, cases = {}, {}
        for s in SETS:
            cs = sets[s]
            keep = np.array([k not in drop for k in cs.keys])
            cases[s] = int(keep.sum())
            lv = {m: factor_rates(y[m, s][keep], cs.ai[keep], cs.ti[keep], w)[0].mean(axis=1)
                  for m in ("pi0.5-Foursquare", "base pi0.5")}  # fmt: skip
            g[s] = lv["pi0.5-Foursquare"] - lv["base pi0.5"]
        g["difference"] = g[LPP] - g[LP]
        rows[row] = {"cases": cases, "gains": {}}
        print(f"  {row}: {cases[LP]:,} and {cases[LPP]:,} cases")
        for name, v in g.items():
            lo, hi = bounds(v)
            if not drop:
                refuse_unless(name, float(v[0]), GAIN_WANT[name])
            rows[row]["gains"][name] = {"pt": float(v[0]), "lo": lo, "hi": hi}
            print(f"    {name:17s} {v[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return rows


def factor_change(sets: dict[str, CaseSet]) -> dict:
    print("\nChange LIBERO-Plus-Plus minus LIBERO-Plus (pt), 95 % interval over the 40 tasks")
    w = draws(np.random.default_rng(SEED))
    out = {}
    for model, (old, new, want) in FACTOR_CHANGE.items():
        side = {}
        for where, stems in ((LP, old), (LPP, new)):
            cs = sets[where]
            per, _ = factor_rates(outcomes(stems, cs), cs.ai, cs.ti, w)
            side[where] = np.column_stack([per, per.mean(axis=1)])
        d = side[LPP] - side[LP]
        refuse_unless(f"{model} seven-axis change", float(d[0, 7]), want)
        out[model] = {}
        print(f"  {model}")
        for i, name in enumerate([*AXES, "seven-axis mean"]):
            lo, hi = bounds(d[:, i])
            out[model][name] = {"pt": float(d[0, i]), "lo": lo, "hi": hi}
            print(f"    {name:22s} {d[0, i]:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{'' if lo <= 0 <= hi else '  excludes 0'}")
    return out


def oft(sets: dict[str, CaseSet]) -> list[dict]:
    print("\nOpenVLA-OFT+ on LIBERO-Plus-Plus: a minus b, paired by case (pt)")
    cs = sets[LPP]
    y = {m: outcomes((stem,), cs) for m, stem in OFT.items()}
    rng = np.random.default_rng(SEED)
    out = []
    for a, b, want in OFT_PAIRS:
        per, total = factor_rates(y[a] - y[b], cs.ai, cs.ti, draws(rng))
        series = {**{ax: per[:, i] for i, ax in enumerate(AXES)}, "seven-axis mean": per.mean(axis=1),
                  "total": total}  # fmt: skip
        refuse_unless(f"{a} minus {b}", float(series["seven-axis mean"][0]), want)
        metrics = {}
        print(f"  {a} minus {b}")
        for name, v in series.items():
            lo, hi = bounds(v)
            metrics[name] = {"d_pt": float(v[0]), "lo": lo, "hi": hi}
            print(f"    {name:22s} {v[0]:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{'' if lo <= 0 <= hi else '  excludes 0'}")
        out.append({"a": a, "b": b, "metrics": metrics})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, help="also write every interval to this file")
    args = ap.parse_args()
    sets = {s: CaseSet(s, read(f)) for s, f in ((LP, "pi05-base-lp"), (LPP, "pi05-base-pass0-lpp"))}
    res = {"boot": BOOT, "seed": SEED, "scores": scores(sets), "gain": gain(sets),
           "factor_change": factor_change(sets), "oft": oft(sets)}  # fmt: skip
    if args.json:
        args.json.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
