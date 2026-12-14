# ABOUTME: The no-op action filter of openvla/openvla's regenerate_libero_dataset.py (MIT), pinned to commit
# ABOUTME: 0ebc5e333ee7a916813bf50db240f1af7ba1d295, applied in the actions' original dtype; it picks the kept frames.
"""`is_noop` is a copy of the function at
https://raw.githubusercontent.com/openvla/openvla/0ebc5e333ee7a916813bf50db240f1af7ba1d295/experiments/robot/libero/regenerate_libero_dataset.py
(openvla/openvla, MIT licence; its copyright notice is in that repository's LICENSE file). Its code is
verbatim; one word of its docstring was changed.

`filtered_kept_indices` reproduces the recurrence of that script's main loop: `prev_action` is the previous KEPT
action, not the previous raw (possibly dropped) one. The kept rows are the frames of the LeRobot LIBERO datasets,
so a re-rendered frame is the same MuJoCo state as a base-mix frame."""
import numpy as np


def is_noop(action, prev_action=None, threshold=1e-4):
    """
    Returns whether an action is a no-op action.

    A no-op action satisfies two criteria:
        (1) All action dimensions, except for the last one (gripper action), are near zero.
        (2) The gripper action is equal to the previous timestep's gripper action.

    Explanation of (2):
        Naively filtering out actions with just criterion (1) is not good because you will
        remove actions where the robot is staying still but opening/closing its gripper.
        So you also need to consider the current state (by checking the previous timestep's
        gripper action as a stand-in) to determine whether the action really is a no-op.
    """
    # Special case: Previous action is None if this is the first action in the episode
    # Then we only care about criterion (1)
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold

    # Normal case: Check both criteria (1) and (2)
    gripper_action = action[-1]
    prev_gripper_action = prev_action[-1]
    return np.linalg.norm(action[:-1]) < threshold and gripper_action == prev_gripper_action


def filtered_kept_indices(actions: np.ndarray, threshold: float = 1e-4) -> list:
    """Row indices of `actions` (shape (T, 7): 6 arm dims + 1 gripper dim) that the original script keeps, in order."""
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"expected actions shape (T, 7), got {actions.shape}")
    kept = []
    prev_action = None
    for i in range(actions.shape[0]):
        action = actions[i]
        if is_noop(action, prev_action, threshold):
            continue
        kept.append(i)
        prev_action = action
    return kept
