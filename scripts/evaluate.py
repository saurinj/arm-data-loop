"""Let the trained policy drive the arm to new targets and measure success."""

import numpy as np
import torch

from arm.expert import distance_to_target, run_episode
from arm.kinematics import forward_kinematics
from arm.policy import Policy, features, MAX_STEP_DEG

L1, L2 = 10, 10
TOLERANCES = (0.1, 1.0, 2.0)


def load_policy(path="data/policy.pt"):
    """Build a Policy and load the trained weights into it."""
    policy = Policy()
    policy.load_state_dict(torch.load(path))
    policy.eval()
    return policy


def rollout(policy, start, target, max_steps=100, tol=0.1):
    """Drive from start toward target with the policy. Return the final distance."""
    current = tuple(start)
    for _ in range(max_steps):
        if distance_to_target(current, target, L1, L2) <= tol:
            break
        inputs = features(np.array([current]), np.array([target]))
        with torch.no_grad():
            step = policy(torch.tensor(inputs).float())[0].numpy() * MAX_STEP_DEG
        
        step = np.clip(step, -MAX_STEP_DEG, MAX_STEP_DEG)
        current = (np.asarray(current) + step + 180) % 360 - 180
        
    return distance_to_target(current, target, L1, L2)


def main(episodes=100, seed=123):
    rng = np.random.default_rng(seed)
    policy = load_policy()
    policy_dist, expert_dist = [], []

    for _ in range(episodes):
        start = rng.uniform(-180, 180), rng.uniform(-180, 180)
        _, target = forward_kinematics(rng.uniform(-180, 180), rng.uniform(-180, 180), L1, L2)

        policy_dist.append(rollout(policy, start, target))
        states, _ = run_episode(start, target, L1, L2)
        expert_dist.append(distance_to_target(states[-1], target, L1, L2))
    for tol in TOLERANCES:
        policy_success = sum(d <= tol for d in policy_dist) / len(policy_dist)
        expert_success = sum(d <= tol for d in expert_dist) / len(expert_dist)
        print(f"tol {tol:.1f} policy {policy_success:.2%} expert {expert_success:.2%}")
    print(f"median policy distance: {np.median(policy_dist):.2f}")
    print(f"median expert distance: {np.median(expert_dist):.2f}")


if __name__ == "__main__":
    main()