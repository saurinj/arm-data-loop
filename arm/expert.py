"""Scripted expert: moves a 2-joint arm to a target in small joint steps.

Plays the role of a human teleoperator: each step becomes one recorded frame.
Angles are in degrees throughout.
"""

import numpy as np

from . import kinematics


def _normalize_deg(angle):
    """Write an angle in the range (-180, 180]."""
    angle = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if angle == -180.0 else angle


def _shortest_delta(current, desired):
    """Signed difference the short way round, in degrees."""
    return (desired - current + 180.0) % 360.0 - 180.0


def choose_goal(current, target, L1, L2):
    """Return the IK solution (theta1, theta2) closest to the current angles.

    Raises ValueError if the target is out of reach.
    """
    x, y = target
    solutions = [
        (_normalize_deg(t1), _normalize_deg(t2))
        for t1, t2 in kinematics.inverse_kinematics(x, y, L1, L2)
    ]

    def joint_travel(solution):
        return sum(_shortest_delta(a, b) ** 2 for a, b in zip(current, solution))

    return min(solutions, key=joint_travel)


def distance_to_target(angles, target, L1, L2):
    """Distance from the hand (at these joint angles) to the target point."""
    _, hand = kinematics.forward_kinematics(angles[0], angles[1], L1, L2)
    return np.hypot(hand[0] - target[0], hand[1] - target[1])


def step_toward(current, goal, max_step_deg):
    """Move each joint toward its goal by at most max_step_deg."""
    result = []
    for now, want in zip(current, goal):
        delta = _shortest_delta(now, want)
        if abs(delta) <= max_step_deg:
            result.append(_normalize_deg(want))
        else:
            result.append(_normalize_deg(now + np.copysign(max_step_deg, delta)))
    return tuple(result)


def run_episode(start, target, L1, L2, max_step_deg=5, tol=0.1, max_steps=100):
    """Move from start angles toward the target point.

    Returns (states, success): states is the start angles followed by the
    angles after every step.
    """
    current = tuple(start)
    states = [current]

    if distance_to_target(current, target, L1, L2) <= tol:
        return states, True

    try:
        goal = choose_goal(current, target, L1, L2)
    except ValueError:
        return states, False

    for _ in range(max_steps):
        current = step_toward(current, goal, max_step_deg)
        states.append(current)
        if distance_to_target(current, target, L1, L2) <= tol:
            return states, True

    return states, False