# ABOUTME: Env wrappers that reproduce a LIBERO-Plus robot-start case on standard LIBERO: controller rebuilt at
# ABOUTME: nominal + offset after every reset, optional recovery teacher replacing the policy's actions.
"""Env-side hook reproducing a LIBERO-Plus robot-init case on the unperturbed scene.

LIBERO-Plus resets a MountedPandaN whose init_qpos = nominal + delta, so the OSC controller is built with the arm AT the
perturbed pose (cached kinematics, goal, initial_ee_*, nullspace target). The benchmark then restores the recorded
nominal state, which moves the arm but leaves every controller cache stale, so the first commands pull the arm back
toward the perturbed pose. After every reset this hook does the same: arm to init_qpos + delta, forward, rebuild the
controller state there (update_initial_joints forces the kinematics update and resets the goal). LIBERO's own
set_init_state then restores the recorded state exactly as in the benchmark. Moving only the nullspace target (the
first version) was far weaker: held-out success stayed ~96% at every magnitude where the benchmark falls 93 -> 58%.
"""
from __future__ import annotations

import numpy as np

from .recovery import RecoveryTeacher

ROBOT_REST_KWARG = "_robot_rest_delta"


class RobotRestEnv:
    """Transparent wrapper; reset/set_init_state/step delegate verbatim unless a recovery teacher is attached, which then
    replaces the policy's actions during recovery. executed_action is what actually reached the env (for recording)."""

    def __init__(self, env, delta, teacher=None):
        self.env = env
        self.teacher, self.executed_action = teacher, None
        self.delta = np.asarray(delta, dtype=float)
        if self.delta.shape != (7,) or not np.isfinite(self.delta).all():
            raise ValueError("robot-rest delta must be 7 finite floats")
        core = env.env
        original_reset_internal = core._reset_internal

        def reset_internal(*args, **kwargs):
            result = original_reset_internal(*args, **kwargs)
            self._apply()
            return result

        core._reset_internal = reset_internal
        self.applied_rest = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _eef_pose(self):
        core = self.env.env
        site = core.robots[0].eef_site_id
        return np.array(core.sim.data.site_xpos[site]), np.array(core.sim.data.site_xmat[site]).reshape(3, 3)

    def _action_scale(self):
        ctrl = self.env.env.robots[0].controller
        return np.broadcast_to(np.asarray(ctrl.output_max, dtype=float) / np.asarray(ctrl.input_max, dtype=float), (6,))

    def set_init_state(self, *args, **kwargs):
        obs = self.env.set_init_state(*args, **kwargs)
        if self.teacher is not None:
            self.teacher.start(*self._eef_pose(), meta={"delta": self.delta.tolist()})
        return obs

    def step(self, action):
        if self.teacher is not None:
            action = self.teacher.act(action, *self._eef_pose(), self._action_scale())
        self.executed_action = np.asarray(action, dtype=np.float32).copy()
        return self.env.step(action)

    def _apply(self):
        core = self.env.env
        robot = core.robots[0]
        target = np.asarray(robot.init_qpos, dtype=float) + self.delta
        core.sim.data.qpos[robot._ref_joint_pos_indexes] = target
        core.sim.forward()
        robot.controller.update_initial_joints(target)  # kinematics cache + goal + nullspace target at the perturbed pose
        self.applied_rest = target

    @property
    def robot_rest_state(self):
        robot = self.env.env.robots[0]
        return {"delta": self.delta.tolist(), "target": None if self.applied_rest is None else self.applied_rest.tolist(),
                "controller_initial_joint": np.asarray(robot.controller.initial_joint, dtype=float).tolist(),
                "joint_pos": np.asarray(robot._joint_positions, dtype=float).tolist()}


class RecoveryEnv:
    """SYSTEM component (never the single-policy entry): the recovery teacher on ANY env, including the LIBERO-Plus
    benchmark env. It reads only the robot's own gripper pose (proprioception): the pose right after the start state is
    restored is 'home'; after the settle steps, if the gripper was dragged beyond tolerance it is steered back, then the
    policy acts. Enabled by LIBERO_SYSTEM_RECOVER (JSON RecoveryTeacher settings); unset = no wrapper."""

    def __init__(self, env, teacher):
        self.env, self.teacher, self.executed_action = env, teacher, None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _core(self):
        core = self.env
        while not hasattr(core, "robots"):
            core = core.env
        return core

    def _eef_pose(self):
        core = self._core(); site = core.robots[0].eef_site_id
        return np.array(core.sim.data.site_xpos[site]), np.array(core.sim.data.site_xmat[site]).reshape(3, 3)

    def set_init_state(self, *args, **kwargs):
        obs = self.env.set_init_state(*args, **kwargs)
        self.teacher.start(*self._eef_pose())
        return obs

    def step(self, action):
        ctrl = self._core().robots[0].controller
        scale = np.broadcast_to(np.asarray(ctrl.output_max, dtype=float) / np.asarray(ctrl.input_max, dtype=float), (6,))
        action = self.teacher.act(action, *self._eef_pose(), scale)
        self.executed_action = np.asarray(action, dtype=np.float32).copy()
        return self.env.step(action)


def wrap_system_recovery(env):
    import json
    import os
    raw = os.environ.get("LIBERO_SYSTEM_RECOVER", "")
    return RecoveryEnv(env, RecoveryTeacher(**json.loads(raw))) if raw else env


def wrap_robot_rest(env, params):
    """Pop our private kwarg (already removed before env construction by the factory) and wrap if present; attach the
    recovery teacher when LIBERO_ROBOT_REST_RECOVER is set."""
    delta = params.get(ROBOT_REST_KWARG)
    return env if delta is None else RobotRestEnv(env, delta, teacher=RecoveryTeacher.from_environment())
