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

def test_split_episodes():
    states, ok = run_episode((0, 0), (10, 10), L1, L2)
    frames = episode_to_frames(states, (10, 10), 1, FPS)

    states2, ok2 = run_episode((0, 0), (16, 0), L1, L2)
    frames2 = episode_to_frames(states2, (16, 0), 2, FPS)

    combined = {name: np.concatenate([frames[name], frames2[name]]) for name in frames}
    combined["success"] = np.array([True, False])

    episodes = list(split_episodes(combined))

    assert len(episodes) == 2
    assert len(episodes[0]["frame_index"]) == 18
    assert len(episodes[1]["frame_index"]) == 15
    assert episodes[0]["success"]
    assert not episodes[1]["success"]
    assert np.all(episodes[0]["episode_index"] == 1)
    assert np.all(episodes[1]["episode_index"] == 2)