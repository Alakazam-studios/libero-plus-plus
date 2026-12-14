# ABOUTME: Recomputes the paper's scores from the per-case files in this folder: each pass's seven-axis mean, total and
# ABOUTME: per-factor rates with 95 % intervals, the pooled two-pass rows, and with --pair A B a paired difference.
"""python3 results/recompute.py                         every file in MANIFEST.json, then the pooled rows
python3 results/recompute.py pi05-base-lp vladrop-lp   only these files
python3 results/recompute.py --interval normal         the paper's intervals (Tables Va and Vb) instead of Wilson
python3 results/recompute.py --pair pi05-foursquare-gpt-lpp pi05-base-pass0-lpp

Standard library only. pt = percentage points. A factor rate is 100 k / n over the factor's n cases; the seven-axis
mean is the unweighted mean of the 7 factor rates; the total is 100 k / n over all cases. Intervals are 95 %: Wilson
score intervals for a factor or the total by default, or +-1.96 binomial SE with --interval normal (the brackets of
Tables Va and Vb). The seven-axis interval is always +-1.96 SE with SE = sqrt(sum of the 7 factor SE^2) / 7. A pooled
row adds the successes and cases of its two passes, so n doubles.

--pair A B: both files must hold the same cases. On a factor of n cases, a_only = cases A succeeded and B failed,
b_only the reverse; d = 100 (a_only - b_only) / n; paired SE = 100 sqrt(a_only + b_only - (a_only - b_only)^2 / n) / n.
Seven-axis: d = mean of the 7 factor d, SE = sqrt(sum of the 7 factor SE^2) / 7 (the factors are disjoint case sets).
Beyond noise when |d| > 1.96 SE. These are case-level intervals; task_bootstrap.py gives the 40-task intervals."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AXES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
        "Background Textures", "Sensor Noise", "Objects Layout")  # fmt: skip
SHORT = dict(zip(AXES, ("Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"), strict=True))
CASES = {"LIBERO-Plus": 10030, "LIBERO-Plus-Plus": 10000}
Z = 1.96


def load(entry: dict) -> dict[str, dict]:
    body = gzip.decompress((HERE / entry["file"]).read_bytes())
    if hashlib.sha256(body).hexdigest() != entry["rows_sha256_uncompressed"]:
        raise SystemExit(f"{entry['file']}: rows differ from MANIFEST.json")
    rows = {r["case_id"]: r for r in map(json.loads, body.decode().splitlines())}
    if len(rows) != CASES[entry["benchmark"]]:
        raise SystemExit(f"{entry['file']}: {len(rows)} cases, {entry['benchmark']} has {CASES[entry['benchmark']]}")
    return rows


def counts(passes: list[dict[str, dict]]) -> dict[str, tuple[int, int]]:
    """(successes, cases) per factor and for 'total', summed over the passes."""
    out = {a: [0, 0] for a in (*AXES, "total")}
    for rows in passes:
        for r in rows.values():
            for key in (r["axis"], "total"):
                out[key][0] += r["success"]
                out[key][1] += 1
    return {k: (k_, n) for k, (k_, n) in out.items()}


def se(k: int, n: int) -> float:
    p = k / n
    return 100 * math.sqrt(p * (1 - p) / n)


def interval(k: int, n: int, method: str) -> tuple[float, float]:
    p = k / n
    if method == "normal":
        return 100 * p - Z * se(k, n), 100 * p + Z * se(k, n)
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return 100 * (centre - half), 100 * (centre + half)


def report(name: str, passes: list[dict[str, dict]], method: str) -> None:
    c = counts(passes)
    rates = {a: 100 * c[a][0] / c[a][1] for a in AXES}
    seven = sum(rates.values()) / len(AXES)
    seven_se = math.sqrt(sum(se(*c[a]) ** 2 for a in AXES)) / len(AXES)
    k, n = c["total"]
    lo, hi = interval(k, n, method)
    print(f"{name}")
    print(f"  {'7-axis mean':12s} {seven:6.2f}  [{seven - Z * seven_se:6.2f}, {seven + Z * seven_se:6.2f}]")
    print(f"  {'total':12s} {100 * k / n:6.2f}  [{lo:6.2f}, {hi:6.2f}]  {k:,} / {n:,} cases")
    for a in AXES:
        lo, hi = interval(*c[a], method)
        print(f"  {SHORT[a]:12s} {rates[a]:6.2f}  [{lo:6.2f}, {hi:6.2f}]  {c[a][0]:,} / {c[a][1]:,}")


def pair(a: dict[str, dict], b: dict[str, dict]) -> list[tuple[str, float, float]]:
    if a.keys() != b.keys():
        raise SystemExit("refused: the two files do not hold the same cases")
    readings = []
    for axis in (*AXES, "total"):
        ids = [k for k, r in a.items() if axis in ("total", r["axis"])]
        n = len(ids)
        a_only = sum(a[k]["success"] and not b[k]["success"] for k in ids)
        b_only = sum(b[k]["success"] and not a[k]["success"] for k in ids)
        d = 100 * (a_only - b_only) / n
        s = 100 * math.sqrt(a_only + b_only - (a_only - b_only) ** 2 / n) / n
        readings.append((SHORT.get(axis, axis), d, s))
    factors = readings[:7]
    d7 = sum(d for _, d, _ in factors) / len(AXES)
    se7 = math.sqrt(sum(s**2 for _, _, s in factors)) / len(AXES)
    return [("7-axis mean", d7, se7), *readings]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", nargs="*", help="file names without .jsonl.gz (default: every file)")
    ap.add_argument("--interval", choices=("wilson", "normal"), default="wilson")
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"), help="two file names without .jsonl.gz")
    args = ap.parse_args()
    manifest = json.loads((HERE / "MANIFEST.json").read_text())
    entries = {e["file"].removesuffix(".jsonl.gz"): e for e in manifest["files"]}
    unknown = [s for s in (*args.stems, *(args.pair or ())) if s not in entries]
    if unknown:
        raise SystemExit(f"not in MANIFEST.json: {', '.join(unknown)}")
    if args.pair:
        a, b = (load(entries[s]) for s in args.pair)
        print(f"{args.pair[0]} minus {args.pair[1]}, paired by case, in pt, 95 % intervals")
        for name, d, s in pair(a, b):
            verdict = "beyond noise" if abs(d) > Z * s else "within noise"
            print(f"  {name:12s} d = {d:+6.2f}  SE = {s:4.2f}  [{d - Z * s:+6.2f}, {d + Z * s:+6.2f}]  {verdict}")
        return
    print(f"success in % of cases, 95 % intervals ({args.interval} for factors and total)\n")
    for stem in args.stems or entries:
        e = entries[stem]
        report(f"{stem}  ({e['benchmark']}, {e['model']}, {e['harness']}, seed {e['seed']})", [load(e)], args.interval)
    if args.stems:
        return
    for p in manifest["pooled"]:
        report(f"pooled: {p['name']}", [load(entries[f.removesuffix('.jsonl.gz')]) for f in p["files"]], args.interval)


if __name__ == "__main__":
    main()
