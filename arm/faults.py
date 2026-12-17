"""Planted faults: break a clean episode in one known way.

Each function returns a new episode dict and never modifies its input.
"""

import numpy as np


def truncate(ep, k=3):
    """Drop the last k frames: the arm stops short of the target."""
    out = {name: data[:-k] for name, data in ep.items() if name != "success"}
    if "success" in ep:
        out["success"] = ep["success"]
    return out


def idle_start(ep, k=20, fps=10):
    """Prepend k frames where the arm sits still: an operator who waited before moving."""
    idle_frames = np.repeat(ep["state"][:1], k, axis=0)
    new_state = np.concatenate([idle_frames, ep["state"]])
    new_action = np.concatenate([idle_frames, ep["action"]])
    n = len(new_state)
    frame_index = np.arange(n)
    timestamp = frame_index / fps
    episode_index = np.full(n, ep["episode_index"][0])
    out = {
        "episode_index": episode_index,
        "frame_index": frame_index,
        "timestamp": timestamp,
        "state": new_state,
        "target": np.tile(ep["target"][0], (n, 1)),
        "action": new_action,
    }
    if "success" in ep:
        out["success"] = ep["success"]
    return out



def jump(ep, i, joint=0, deg=30):
    """Spike one joint by deg at frame i: a sensor glitch or a jerk."""
    new_action = ep["action"].copy()
    new_action[i, joint] += deg
    new_state = ep["state"].copy()
    new_state[i + 1, joint] += deg
    return {**ep, "action": new_action, "state": new_state}


def duplicate_frame(ep, i):
    """Repeat frame i, including its timestamp: a logging bug."""
    out = {name: np.concatenate([data[:i], data[i:i+1], data[i:]]) for name, data in ep.items() if name != "success"}
    if "success" in ep:
        out["success"] = ep["success"]
    return out