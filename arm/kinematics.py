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

if __name__ == "__main__":
    # Example usage
    
    L1 = 10       # length of first link
    L2 = 10       # length of second link

    tests = [
        # (theta1, theta2, expected hand)
        (0,  0,  (20, 0)),
        (0,  90, (10, 10)),
        (90, 0,  (0, 20)),
        (90, 90, (-10, 10)),
    ]

    for theta1, theta2, expected in tests:
        elbow, hand = forward_kinematics(theta1, theta2, L1, L2)
        hand = (round(hand[0], 3), round(hand[1], 3))
        ok = np.allclose(hand, expected)
        print(f"theta1={theta1:>3}  theta2={theta2:>3}  hand={hand}  expected={expected}  {'PASS' if ok else 'FAIL'}")