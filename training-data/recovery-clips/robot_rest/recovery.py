# ABOUTME: Scripted recovery teacher: after the settle steps, a delta-EEF servo back to the gripper pose of the
# ABOUTME: restored start, then hand-over to the policy; logs one JSON line per finished recovery.
"""Scripted recovery teacher for the robot-init axis: steer the gripper back to the pose it had at the restored start.

During the benchmark's settle steps the stale controller pulls the arm toward the perturbed posture, so the policy
starts from a displaced gripper. The teacher, after the settle steps, replaces the policy's actions with a delta-EEF
servo in the policy's own action space (OSC_POSE deltas, gripper open) toward the gripper pose captured when
set_init_state restored the start, until within tolerance or out of steps; afterwards actions pass through untouched.
It reads privileged sim state, so it only produces demonstrations and expert labels (DAgger), never benchmark actions.
Enabled by LIBERO_ROBOT_REST_RECOVER: a JSON object of RecoveryTeacher settings ("{}" = defaults); an optional
"log_dir" appends one JSON line per finished recovery (steps used, final errors, the episode's delta) for probes.
"observe": true never acts: it logs the gripper's distance from its start pose when the settle steps end and again
observe_steps policy steps later, to measure whether a trained policy re-centres by itself.
"""
from __future__ import annotations

import json
import os

import numpy as np

RECOVER_ENV = "LIBERO_ROBOT_REST_RECOVER"


def rotation_log(r):
    """Axis-angle vector of a rotation matrix (world frame), robust near 0 and pi."""
    cos = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle > 1e-4:
        axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * np.sin(angle))
        return axis * angle
    # near pi: axis from the diagonal of (R + I) / 2 = a a^T
    m = (r + np.eye(3)) / 2.0
    i = int(np.argmax(np.diag(m)))
    axis = m[:, i] / np.sqrt(m[i, i])
    return axis / np.linalg.norm(axis) * angle


def servo_action(pos, mat, home_pos, home_mat, scale, *, gain=1.0):
    """7-dim delta-EEF action moving (pos, mat) toward (home_pos, home_mat).

    robosuite OSC_POSE: goal_pos = pos + a[:3] * scale[:3], goal_ori = axisangle(a[3:6] * scale[3:6]) @ mat, so the
    unclipped action reaches home in one step; gain < 1 undershoots. Gripper stays open (-1).
    """
    err = np.concatenate([np.asarray(home_pos) - np.asarray(pos), rotation_log(np.asarray(home_mat) @ np.asarray(mat).T)])
    arm = np.clip(gain * err / np.asarray(scale, dtype=float), -1.0, 1.0)
    return np.concatenate([arm, [-1.0]])


class RecoveryTeacher:
    """Per-episode state machine: settle pass-through -> servo toward home -> hand over to the policy."""

    def __init__(self, settle_steps=10, max_steps=60, pos_tol=0.01, ori_tol=0.05, gain=1.0, log_dir=None,
                 observe=False, observe_steps=15):
        self.observe, self.observe_steps, self.settle_err = bool(observe), int(observe_steps), None
        self.settle_steps, self.max_steps = int(settle_steps), int(max_steps)
        self.pos_tol, self.ori_tol, self.gain = float(pos_tol), float(ori_tol), float(gain)
        self.log_dir, self.home, self.meta = log_dir, None, {}
        self.episodes = []  # one summary per finished recovery

    @classmethod
    def from_environment(cls):
        raw = os.environ.get(RECOVER_ENV, "")
        return cls(**json.loads(raw)) if raw else None

    def start(self, pos, mat, meta=None):
        self.home, self.meta = (np.array(pos, dtype=float), np.array(mat, dtype=float)), dict(meta or {})
        self.t, self.used, self.active = 0, 0, True

    def _finish(self, pos_err, ori_err):
        self.active = False
        summary = {"steps": self.used, "pos_err": pos_err, "ori_err": ori_err,
                   "converged": pos_err < self.pos_tol and ori_err < self.ori_tol, **self.meta}
        if self.observe:
            summary.update(observe=True, steps=self.observe_steps, settle_pos_err=self.settle_err[0],
                           settle_ori_err=self.settle_err[1])
        self.episodes.append(summary)
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, f"recovery-{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(summary) + "\n")

    def errors(self, pos, mat):
        return (float(np.linalg.norm(self.home[0] - np.asarray(pos))),
                float(np.linalg.norm(rotation_log(self.home[1] @ np.asarray(mat).T))))

    def act(self, action, pos, mat, scale):
        """The action to execute this step: the policy's, or the servo's while recovering."""
        if self.home is None or not self.active:
            return action
        self.t += 1
        if self.t <= self.settle_steps:
            return action
        if self.observe:  # measure only: the policy's action always executes
            if self.t == self.settle_steps + 1:
                self.settle_err = self.errors(pos, mat)
            if self.t == self.settle_steps + 1 + self.observe_steps:
                self._finish(*self.errors(pos, mat))
            return action
        pos_err, ori_err = self.errors(pos, mat)
        if (pos_err < self.pos_tol and ori_err < self.ori_tol) or self.used >= self.max_steps:
            self._finish(pos_err, ori_err)
            return action
        self.used += 1
        return servo_action(pos, mat, *self.home, scale, gain=self.gain)
