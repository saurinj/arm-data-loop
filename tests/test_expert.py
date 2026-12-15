import numpy as np
from arm.expert import run_episode, _shortest_delta
from arm.kinematics import forward_kinematics

def test_reaches_target_in_18_steps():
    states, ok = run_episode((0, 0), (10, 10), 10, 10)
    assert ok
    assert len(states) - 1 == 18
    assert np.allclose(states[-1], (0, 90))

def test_reaches_target():
    rng = np.random.default_rng(42)
    for _ in range(25):
        _, (hand_x, hand_y) = forward_kinematics(rng.uniform(-180, 180), rng.uniform(-180, 180), 10, 10)
        _, ok = run_episode((rng.uniform(-180, 180), rng.uniform(-180, 180)), (hand_x, hand_y), 10, 10)
        assert ok

def test_unreachable():
    states, ok = run_episode((0, 0), (25, 0), 10, 10)
    assert not ok
    assert states == [(0, 0)]

def test_no_step_over_5():
    states, ok = run_episode((0, 0), (10, 10), 10, 10)
    assert ok
    for before, after in zip(states, states[1:]):
        for a, b in zip(before, after):
            assert abs(_shortest_delta(a, b)) <= 5 + 1e-9