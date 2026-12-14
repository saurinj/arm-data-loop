import numpy as np
import pytest
from arm.kinematics import forward_kinematics, inverse_kinematics

@pytest.mark.parametrize("theta1, theta2, expected", [
    (0,  0,  (20, 0)),
    (0,  90, (10, 10)),
    (90, 0,  (0, 20)),
    (90, 90, (-10, 10)),
])
def test_hand_position(theta1, theta2, expected):
    
    _, hand = forward_kinematics(theta1, theta2, 10, 10)
    assert np.allclose(hand, expected)


def test_inverse_kinematics_round_trips_both_solutions():
    rng = np.random.default_rng(42)

    for _ in range(25):
        theta1 = rng.uniform(-180, 180)
        theta2 = rng.uniform(-180, 180)
        _, target = forward_kinematics(theta1, theta2, 10, 10)

        solution_a, solution_b = inverse_kinematics(
            target[0], target[1], 10, 10
        )

        for solution in (solution_a, solution_b):
            _, hand = forward_kinematics(*solution, 10, 10)
            assert np.allclose(hand, target)

def test_unreachable_target_raises():
    with pytest.raises(ValueError):
        inverse_kinematics(25, 0, 10, 10)

def test_full_reach_target_is_reachable():
    x = 20 * np.cos(np.deg2rad(45))
    y = 20 * np.sin(np.deg2rad(45))
    solution_a, _ = inverse_kinematics(x, y, 10, 10)
    assert np.allclose(solution_a, (45, 0))   # straight arm pointing at 45°