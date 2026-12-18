import numpy as np
import pytest

torch = pytest.importorskip("torch")

from arm.policy import Policy, features, step_targets
from arm.expert import run_episode
from arm.recorder import episode_to_frames

def test_18_step_episode():
    L1, L2 = 10, 10
    FPS = 10
    target_xy = (10, 10)
    states, ok = run_episode((0, 0), target_xy, L1, L2)
    frames = episode_to_frames(states, target_xy, 1, FPS)

    policy = Policy()
    inputs = features(frames["state"], frames["target"])
    outputs = policy(torch.tensor(inputs).float())
    steps = step_targets(frames["state"], frames["action"])

    assert inputs.shape == (18, 6)
    assert outputs.shape == (18, 2)
    assert steps.shape == (18, 2)
    assert np.allclose(steps, (0,1))

    
