# ABOUTME: Robot-start recovery package: the per-episode joint-offset selector, the env hook that applies it,
# ABOUTME: and the scripted recovery teacher that steers the gripper back (adapted from the LIBERO-Plus RL pipeline).
"""Robot-initial-state axis of LIBERO-Plus, reproduced on standard LIBERO for RL.

LIBERO-Plus robot-init cases load a MountedPandaN whose init_qpos is the nominal rest posture plus a random unit
direction times 0.1-0.5 rad. The benchmark then restores the base task's recorded state, so the arm starts nominal,
but robosuite's OSC controller keeps the perturbed posture as its nullspace target (controller.initial_joint is
captured at reset; set_init_state never updates it). This package applies exactly that: a per-episode rest-posture
delta pushed into the controller after every reset, with fresh directions that never reuse the benchmark's. The
recovery teacher (recovery.py) is the privileged expert for demonstrations and DAgger labels on this axis.
"""
from .recovery import RECOVER_ENV, RecoveryTeacher
from .runtime import ROBOT_REST_KWARG, RecoveryEnv, RobotRestEnv, wrap_robot_rest, wrap_system_recovery
from .selector import RobotRestSelector

__all__ = ["RECOVER_ENV", "ROBOT_REST_KWARG", "RecoveryEnv", "RecoveryTeacher", "RobotRestEnv", "RobotRestSelector",
           "wrap_robot_rest", "wrap_system_recovery"]
