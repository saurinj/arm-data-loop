import pytest

from arm.recorder import episode_to_frames
from arm.expert import run_episode

import numpy as np

L1, L2 = 10, 10
FPS = 10

def test_episode_to_frames_in_18_steps():
    target_xy = (10, 10)
    states, ok = run_episode((0, 0), target_xy, L1, L2)
    frames = episode_to_frames(states, target_xy, 1, FPS)

    assert ok
    assert len(frames["frame_index"]) == 18
    for i, ts in enumerate(frames["timestamp"]):
        assert ts == pytest.approx(i / FPS)
    assert np.allclose(frames["state"][1:], frames["action"][:-1])
    assert np.all(frames["episode_index"] == 1)
    assert np.allclose(frames["target"], target_xy)

def test_one_state_episode():
    target_xy = (25,0)
    frames = episode_to_frames([(0, 0)], target_xy, 1, FPS)
    assert len(frames["frame_index"]) == 0