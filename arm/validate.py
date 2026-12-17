"""Validation checks for recorded arm episodes.

Each check takes one episode (a dict of columns) and returns True if the
episode should be flagged.
"""

import numpy as np

from arm.expert import distance_to_target, _shortest_delta

def split_episodes(data):
    """Yield one dict of columns per episode, from the flat table.

    data: the loaded .npz (or any dict) with per-frame columns
    (episode_index, frame_index, timestamp, state, target, action)
    and a per-episode success array.
    """
    episode_indices = np.unique(data["episode_index"])
    for position, ep_idx in enumerate(episode_indices):
        mask = data["episode_index"] == ep_idx
        ep = {name: data[name][mask] for name in data if name != "success"}
        ep["success"] = data["success"][position]
        yield ep


def missed_target(ep, L1, L2, tol=0.1):
    """True if the final pose doesn't put the hand within tol of the target."""
    last_action = ep["action"][-1]
    return distance_to_target(last_action, ep["target"][-1], L1, L2) > tol

def slower_than_needed(ep, max_step_deg=5, slack=2):
    """True if the episode has more than slack frames beyond the fewest its move needs."""
    biggest_move = np.max(np.abs(_shortest_delta(ep["state"][0], ep["action"][-1])))
    ideal = np.ceil(biggest_move / max_step_deg)
    return len(ep["frame_index"]) > ideal + slack


def unsafe_step(ep, max_step_deg=5):
    """True if any joint moves more than max_step_deg in one frame (state → action)."""
    steps = _shortest_delta(ep["state"], ep["action"])
    return np.any(np.abs(steps) > max_step_deg + 1e-9)


def bad_timestamps(ep, fps=10):
    """True if consecutive timestamps aren't 1/fps apart (dropped or duplicated frames)."""
    gaps = np.diff(ep["timestamp"])
    return not np.allclose(gaps, 1 / fps)