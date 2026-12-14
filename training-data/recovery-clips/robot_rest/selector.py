# ABOUTME: Which 7-D joint offset (unit direction x magnitude in rad) each episode's robot start gets,
# ABOUTME: from a train spec (random per episode) or a held-out/generation spec (fixed per task and trial).
"""Which rest-posture delta each episode gets.

Specs (JSON, schema robot-rest-v1) come from two role-specific env vars: LIBERO_ROBOT_REST_TRAIN is read only by
training envs and LIBERO_ROBOT_REST_HELDOUT only by evaluation envs (a training run also builds eval envs):
  train:   {"mode": "train", "seed": int, "magnitudes": [...], "weights": [...]} -- a fresh random unit direction
           per episode from default_rng([seed, env_seed]); never reads the task sampler's RNG.
  heldout: {"mode": "heldout", "seed": int, "rows": [{"task_name", "trial_index", "magnitude", "delta"}]} -- a fixed
           delta per (task, trial) for paired before/after evaluation.
Each role refuses the other's spec, so a held-out delta can never reach a training env or the reverse.
"""
from __future__ import annotations

import json
import os

import numpy as np

SCHEMA = "robot-rest-v1"
BENCHMARK_MAGNITUDES = (0.1, 0.2, 0.3, 0.4, 0.5)


def unit_direction(rng):
    v = rng.standard_normal(7)
    return v / np.linalg.norm(v)


def heldout_rows(task_names, trials_per_task, seed):
    """Deterministic held-out set: trial t of each task gets magnitude BENCHMARK_MAGNITUDES[t % 5]."""
    rows = []
    for ti, name in enumerate(task_names):
        for t in range(trials_per_task):
            rng = np.random.default_rng([int(seed), ti, t])
            m = BENCHMARK_MAGNITUDES[t % len(BENCHMARK_MAGNITUDES)]
            rows.append({"task_name": name, "trial_index": t, "magnitude": m,
                         "delta": (unit_direction(rng) * m).tolist()})
    return rows


class RobotRestSelector:
    def __init__(self, spec, *, env_seed=0):
        if spec.get("schema") != SCHEMA:
            raise ValueError(f"robot-rest spec schema must be {SCHEMA}")
        self.mode = spec["mode"]
        if self.mode == "train":
            self.magnitudes = np.asarray(spec["magnitudes"], dtype=float)
            w = np.asarray(spec["weights"], dtype=float)
            if len(w) != len(self.magnitudes) or (w < 0).any() or w.sum() <= 0:
                raise ValueError("robot-rest weights must be non-negative and match magnitudes")
            self.weights = w / w.sum()
            self.rng = np.random.default_rng([int(spec["seed"]), int(env_seed)])
        elif self.mode == "heldout":
            self.table = {(r["task_name"], int(r["trial_index"])): np.asarray(r["delta"], dtype=float) for r in spec["rows"]}
        else:
            raise ValueError("robot-rest mode must be train or heldout")

    @classmethod
    def from_environment(cls, *, is_eval, suite_name, libero_type, seed, task_names):
        path = os.environ.get("LIBERO_ROBOT_REST_HELDOUT" if is_eval else "LIBERO_ROBOT_REST_TRAIN", "")
        if not path:
            return None
        spec = json.load(open(path))
        if libero_type != "standard" or suite_name != "libero_joint40":
            raise ValueError("robot-rest perturbation requires standard LIBERO joint40")
        want = "heldout" if is_eval else "train"
        if spec.get("mode") != want:
            raise ValueError(f"{'evaluation' if is_eval else 'training'} envs need a {want} robot-rest spec, got {spec.get('mode')!r}")
        selector = cls(spec, env_seed=seed)
        if is_eval and not {n for n, _ in selector.table} <= set(task_names):
            raise ValueError("held-out robot-rest rows name tasks outside the live suite")
        return selector

    def delta(self, task_name, trial_index):
        if self.mode == "heldout":
            return self.table[(task_name, int(trial_index))].tolist()
        m = self.rng.choice(self.magnitudes, p=self.weights)
        return (unit_direction(self.rng) * m).tolist()
