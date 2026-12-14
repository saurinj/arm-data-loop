import numpy as np
import pytest
from arm.kinematics import forward_kinematics

@pytest.mark.parametrize("theta1, theta2, expected", [
    (0,  0,  (20, 0)),
    (0,  90, (10, 10)),
    (90, 0,  (0, 20)),
    (90, 90, (-10, 10)),
])
def test_hand_position(theta1, theta2, expected):
    _, hand = forward_kinematics(theta1, theta2, 10, 10)
    assert np.allclose(hand, expected)