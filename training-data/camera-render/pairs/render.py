# ABOUTME: Scene reader for the render driver on the pinned LIBERO-Plus fork: builds a task's env (optionally at a
# ABOUTME: name-encoded camera pose), restores recorded demo states, aligns fixtures, and reads policy-view frames.
"""The functions pairs/driver.py calls as `cv.<name>`: RES, make_env, restore, align_fixtures, agentview_pose,
read_frame. Runs inside a render image (Python 3.8, OSMesa) or any env with the pinned fork installed.

Why restoring states is enough: in the LIBERO HDF5 release, `obs[i]` is recorded AFTER action i, so the observation the
policy saw BEFORE action i is the rendering of `states[i]` (measured on a libero_10 SCENE5 file: states[i] vs obs[i-1]
gives ee_pos within 0.4 mm and 1.3-1.6/255 mean abs diff at 128 px, the residual on edges only). The actions are the
demo's own, so there is no replay and no success filter."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

RES = 256


class RenderRefused(RuntimeError):
    pass


def view_suffix(view) -> str:
    """The fork's name-encoded agentview pose (env_wrapper.py:207-219); angles written mod 360 as the case names do."""
    h, v, s, r, e = (int(x) for x in view)
    return "_view_%d_%d_%d_%d_%d_initstate_0" % (h % 360, v % 360, s, r % 360, e % 360)


def make_env(scene: str, view=None, resolution: int = RES, seed: int = 0):
    """`scene` is a bddl path relative to the fork's bddl_files (e.g. libero_10/<task>.bddl or a variant file).
    A missing file refuses: the fork must never fall back to a default scene."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    rel = scene[len("bddl_files/") :] if scene.startswith("bddl_files/") else scene
    rel = rel.split("libero/libero/bddl_files/")[-1]
    path = Path(get_libero_path("bddl_files")) / rel
    if not path.is_file():
        raise RenderRefused("scene %s does not exist in the pinned fork" % path)
    name = str(path)[: -len(".bddl")] + (view_suffix(view) if view is not None else "") + ".bddl"
    env = OffScreenRenderEnv(bddl_file_name=name, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    env.reset()
    return env


def aa_robosuite(quat):
    """robosuite's quat2axisangle (xyzw), with no antipodal map."""
    q = np.array(quat, dtype=np.float64)
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * math.acos(q[3]) / den


def read_frame(obs):
    """(agentview, wrist, 8-D state) in lerobot/libero's convention: both images flipped [::-1, ::-1], state =
    eef_pos + axis-angle + gripper qpos."""
    return (
        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
        np.concatenate([obs["robot0_eef_pos"], aa_robosuite(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]),
    )


def restore(env, state):
    width = env.sim.get_state().flatten().shape[0]
    if width != state.shape[0]:
        raise RenderRefused("env state width %d != demo state width %d" % (width, state.shape[0]))
    return env.regenerate_obs_from_state(state)


def align_fixtures(env, model_xml: str, apply: bool = True) -> dict:
    """Place every jointless named body (the scene's fixtures: stove, cabinet, rack...) where the DEMO's own stored model
    had it. LIBERO samples fixture placement at reset and each HDF5 demo stores its own in `model_file`; restoring
    `states` moves only jointed bodies. Measured on libero_goal put_the_bowl_on_the_stove demo_0: without this, the
    wine rack sat 15.5 mm, the stove 11.9 mm and the cabinet 11.4 mm from the recorded frames' positions."""
    m = env.sim.model
    moved, missing = {}, []
    for b in ET.fromstring(model_xml).iter("body"):
        n = b.get("name")
        if not n:
            continue
        try:
            j = m.body_name2id(n)
        except Exception:
            missing.append(n)
            continue
        if m.body_jntnum[j] != 0:
            continue
        pos = np.array([float(x) for x in (b.get("pos") or "0 0 0").split()])
        quat = np.array([float(x) for x in (b.get("quat") or "1 0 0 0").split()])
        d = float(np.abs(pos - m.body_pos[j]).max())
        if d > 1e-6 or float(np.abs(quat - m.body_quat[j]).max()) > 1e-6:
            if apply:  # apply=False only measures how far the env's own reset placement sits from the demo's
                m.body_pos[j] = pos
                m.body_quat[j] = quat
            moved[n] = round(d * 1000, 3)
    if apply:
        env.sim.forward()
    return {"moved_mm": moved, "max_mm": max(moved.values()) if moved else 0.0, "unmatched_bodies": len(missing)}


def agentview_pose(env):
    cid = env.sim.model.camera_name2id("agentview")
    return [float(x) for x in env.sim.model.cam_pos[cid]] + [float(x) for x in env.sim.model.cam_quat[cid]]
