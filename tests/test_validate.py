from arm.validate import split_episodes, missed_target
from arm.expert import run_episode
from arm.recorder import episode_to_frames

import numpy as np

L1, L2 = 10, 10
FPS = 10

def test_clean_episode():
    target_xy = (10, 10)
    states, ok = run_episode((0, 0), target_xy, L1, L2)
    frames = episode_to_frames(states, target_xy, 1, FPS)
    assert not missed_target(frames, L1, L2)

def test_truncated_episode():
    target_xy = (10, 10)
    states, ok = run_episode((0, 0), target_xy, L1, L2)
    frames = episode_to_frames(states, target_xy, 1, FPS)
    truncated = {name: col[:-3] for name, col in frames.items()}
    assert missed_target(truncated, L1, L2)