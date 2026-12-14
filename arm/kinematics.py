import numpy as np

def forward_kinematics(theta1_deg, theta2_deg, L1, L2):
    """Return the elbow and hand positions for a two-link planar arm."""
    theta1 = np.deg2rad(theta1_deg)
    theta2 = np.deg2rad(theta2_deg)

    elbow_x = L1 * np.cos(theta1)
    elbow_y = L1 * np.sin(theta1)

    hand_x = elbow_x + L2 * np.cos(theta1 + theta2)
    hand_y = elbow_y + L2 * np.sin(theta1 + theta2)

    return (elbow_x, elbow_y), (hand_x, hand_y)

def inverse_kinematics(x, y, L1, L2):
    """Return the two possible sets of angles (theta1, theta2) for a given hand position."""
    D = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    if np.abs(D) > 1 + 1e-9:
        raise ValueError("Position is unreachable.")
    D = np.clip(D, -1.0, 1.0)

    theta2_a = np.arctan2(np.sqrt(1 - D**2), D)
    theta2_b = np.arctan2(-np.sqrt(1 - D**2), D)

    k1_a = L1 + L2 * np.cos(theta2_a)
    k2_a = L2 * np.sin(theta2_a)
    theta1_a = np.arctan2(y, x) - np.arctan2(k2_a, k1_a)

    k1_b = L1 + L2 * np.cos(theta2_b)
    k2_b = L2 * np.sin(theta2_b)
    theta1_b = np.arctan2(y, x) - np.arctan2(k2_b, k1_b)

    return (np.rad2deg(theta1_a), np.rad2deg(theta2_a)), (np.rad2deg(theta1_b), np.rad2deg(theta2_b))
