# ABOUTME: Rollout recorder: an outer env wrapper that writes each successful episode as one npz (policy-view frames,
# ABOUTME: 8-D state, executed 7-D actions, meta with the scene file and the robot-start offset).
"""Worker-side recording wrapper. Enabled by LIBERO_RECORD_DIR (output dir) with LIBERO_RECORD_SKIP settle steps.
LIBERO_RECORD_MAX_STEPS=N (clips only) also writes a FAILED episode when it reaches N steps (the benchmark budget plus
its settle steps); by default only successes are written (training data)."""
from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np

RECORD_DIR_ENV = "LIBERO_RECORD_DIR"
_COUNTER = itertools.count()


def policy_view(obs):
    """What RLinf feeds the policy: 180-degree rotated frames and eef_pos + axis-angle + gripper qpos. Under the camera
    teacher the recorded front frame is the student's perturbed view, not the nominal one the teacher acted from."""
    from rlinf.envs.sim.libero.utils import get_libero_image, get_libero_wrist_image, quat2axisangle
    if "agentview_image_student" in obs:
        obs = {**obs, "agentview_image": obs["agentview_image_student"]}
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return (np.ascontiguousarray(get_libero_image(obs), dtype=np.uint8),
            np.ascontiguousarray(get_libero_wrist_image(obs), dtype=np.uint8), state.astype(np.float32))


class RecordingEnv:
    """Transparent wrapper: set_init_state starts an episode, step appends (frame before the action, executed action)."""

    def __init__(self, env, out_dir, *, skip, meta, view=policy_view, max_steps=0):
        self.env, self.out_dir, self.skip, self.meta, self.view = env, out_dir, int(skip), dict(meta), view
        self.max_steps = int(max_steps)
        self._frames, self._obs, self._since_start, self._active = [], None, 0, False
        os.makedirs(out_dir, exist_ok=True)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _start(self, obs):
        self._frames, self._obs, self._since_start, self._active = [], obs, 0, True

    def reset(self, *args, **kwargs):
        self._active = False  # a reset without a restored start state is not an episode we can label
        return self.env.reset(*args, **kwargs)

    def set_init_state(self, *args, **kwargs):
        obs = self.env.set_init_state(*args, **kwargs)
        self._start(obs)
        return obs

    def step(self, action):
        prev = self._obs
        result = self.env.step(action)
        obs, done = result[0], bool(result[2])
        executed = getattr(self.env, "executed_action", None)  # an inner teacher may have replaced the action
        if executed is not None:
            action = executed
        if self._active:
            self._since_start += 1
            if self._since_start > self.skip:  # settle steps (dummy actions) are not part of the demonstration
                self._frames.append((prev, np.asarray(action, dtype=np.float32).copy()))
            if done:
                if self._frames:
                    self._write(success=True)
                self._active = False
            elif self.max_steps and self._since_start >= self.max_steps:
                if self._frames:
                    self._write(success=False)
                self._active = False
        self._obs = obs
        return result

    def _write(self, success=True):
        views = [self.view(o) for o, _ in self._frames]
        name = f"ep_{os.getpid()}_{next(_COUNTER):06d}_{int(time.time() * 1000)}.npz"
        tmp = os.path.join(self.out_dir, "." + name)
        with open(tmp, "wb") as f:
            np.savez_compressed(f, front=np.stack([v[0] for v in views]), wrist=np.stack([v[1] for v in views]),
                                state=np.stack([v[2] for v in views]), action=np.stack([a for _, a in self._frames]),
                                meta=np.frombuffer(json.dumps({**self.meta, "success": success}).encode(), dtype=np.uint8))
        os.replace(tmp, os.path.join(self.out_dir, name))


def wrap_recording(env, params):
    """Outermost wrapper when LIBERO_RECORD_DIR is set; meta carries the scene file, instruction and perturbation."""
    out = os.environ.get(RECORD_DIR_ENV, "")
    if not out:
        return env
    meta = {"bddl_file_name": params.get("bddl_file_name"), "robot_rest_delta": params.get("_robot_rest_delta"),
            "layout_bddl": params.get("_layout_bddl"), "language": getattr(env, "language_instruction", None)}
    return RecordingEnv(env, out, skip=int(os.environ.get("LIBERO_RECORD_SKIP", "10")), meta=meta,
                        max_steps=int(os.environ.get("LIBERO_RECORD_MAX_STEPS", "0")))
