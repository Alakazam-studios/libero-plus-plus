# ABOUTME: Writes a recovery-clip generation spec: for one seed, a fixed robot-start joint offset per (task, trial)
# ABOUTME: of the 40 LIBERO tasks x 50 trials, magnitudes cycled 0.1-0.5 rad weighted to the hard end.
"""Generation spec for filtered self-training: a fixed robot-rest delta per (task, trial) from a GENERATION seed
(never the benchmark's 42 or the held-out 777), magnitudes weighted toward the hard end. Usage: make_gen_spec.py SEED OUT
(needs RLinf's LIBERO env patched with the joint40 suite: the 40 tasks of the four LIBERO suites, in suite order)"""
import json, sys
import numpy as np
from robot_rest.selector import SCHEMA, unit_direction
from rlinf.envs.sim.libero.utils import get_benchmark_overridden

seed, out = int(sys.argv[1]), sys.argv[2]
assert seed not in (42, 777, 20260922), "generation seed must differ from benchmark, held-out and RL-train seeds"
suite = get_benchmark_overridden("libero_joint40")()
tasks = [suite.get_task(i).name for i in range(suite.get_num_tasks())]
CYCLE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.4, 0.5)
rows = []
for ti, name in enumerate(tasks):
    for t in range(50):
        m = CYCLE[t % len(CYCLE)]
        rows.append({"task_name": name, "trial_index": t, "magnitude": m,
                     "delta": (unit_direction(np.random.default_rng([seed, ti, t])) * m).tolist()})
json.dump({"schema": SCHEMA, "mode": "heldout", "seed": seed, "purpose": "rft-generation", "rows": rows}, open(out, "w"))
print(len(rows))
