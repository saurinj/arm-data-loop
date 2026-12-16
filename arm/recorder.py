"""Recorder: turns an expert episode's states into training frames.

Frame i pairs what the arm saw (state i, target) with what the expert
did next (action = state i + 1), so N states give N - 1 frames.
"""

import numpy as np

def episode_to_frames(states, target, episode_index, fps):
    """Return one episode as columns: a dict of equal-length arrays."""
    states = np.asarray(states, dtype=float)
    state = states[:-1]
    action = states[1:]
    n = len(state)
    frame_index = np.arange(n)

    return {
        "episode_index": np.full(n, episode_index),
        "frame_index": frame_index,
        "timestamp": frame_index / fps,
        "state": state,
        "target": np.tile(target, (n, 1)),
        "action": action,
    }
