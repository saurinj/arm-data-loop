"""Record seeded scripted-expert episodes for the 2-joint arm."""

from pathlib import Path

from arm.recorder import episode_to_frames
from arm.expert import run_episode
from arm.kinematics import forward_kinematics

import numpy as np

L1, L2 = 10, 10

def record(episodes=200, fps=10, seed=42, output=Path("data/arm_demos.npz")):
    rng = np.random.default_rng(seed)
    episode_frames = []
    successes = []

    for episode in range(episodes):
        start = rng.uniform(-180, 180), rng.uniform(-180, 180)
        _, target = forward_kinematics(rng.uniform(-180, 180), rng.uniform(-180, 180), L1, L2)
        states, ok = run_episode(start, target, L1, L2)
        episode_frames.append(episode_to_frames(states, target, episode, fps))
        successes.append(ok)

    columns = {
        name: np.concatenate([frames[name] for frames in episode_frames])
        for name in episode_frames[0]
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, success=np.array(successes), **columns)
    total = len(columns["frame_index"])
    print(f"Saved {episodes} episodes ({sum(successes)} succeeded), {total} frames at {fps} fps to {output}")


if __name__ == "__main__":
    record()
