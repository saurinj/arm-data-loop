import matplotlib.pyplot as plt
from arm.kinematics import forward_kinematics

L1, L2 = 10, 10
poses = [(0, 0), (0, 90), (90, 0), (90, 90)]   # (theta1, theta2) in degrees

for theta1, theta2 in poses:
    elbow, hand = forward_kinematics(theta1, theta2, L1, L2)

    xs = [0, elbow[0], hand[0]]   # base → elbow → hand, x values
    ys = [0, elbow[1], hand[1]]   # base → elbow → hand, y values

    # YOUR LINE: draw xs vs ys as one connected line with dots at each joint,
    # labelled with the two angles so the legend says which pose is which
    plt.plot(xs, ys, marker='o', label=f'theta1={theta1}, theta2={theta2}')

plt.axis('equal')                 # same scale on x and y, so the arm isn't stretched
plt.grid(True)
plt.legend()
plt.title('2-joint arm: forward kinematics')
plt.savefig('docs/arm_poses.png')
plt.show()