"""Train the policy on recorded expert episodes (behavior cloning)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from arm.policy import Policy, features, step_targets
from arm.validate import split_episodes

VAL_FRACTION = 0.2
EPOCHS = 500
LR = 1e-3


def split_train_val(episodes, rng):
    """Shuffle episodes and hold out VAL_FRACTION of them — split by episode, not frame."""
    order = rng.permutation(len(episodes))
    split = int(len(episodes) * (1 - VAL_FRACTION))
    return [episodes[i] for i in order[:split]], [episodes[i] for i in order[split:]]


def to_tensors(episodes):
    """Stack features and step targets from these episodes → (inputs, targets) float tensors."""
    inputs = np.concatenate([features(ep["state"], ep["target"]) for ep in episodes])
    targets = np.concatenate([step_targets(ep["state"], ep["action"]) for ep in episodes])
    return torch.tensor(inputs).float(), torch.tensor(targets).float()


def train(path="data/arm_demos.npz", seed=0, output=Path("data/policy.pt")):
    torch.manual_seed(seed)
    episodes = list(split_episodes(np.load(path)))
    train_eps, val_eps = split_train_val(episodes, np.random.default_rng(seed))
    x_train, y_train = to_tensors(train_eps)
    x_val, y_val = to_tensors(val_eps)

    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for epoch in range(EPOCHS):
        predicted = policy(x_train)              # 1. guess the step for every training frame
        loss = loss_fn(predicted, y_train)       # 2. how wrong: average squared error
        optimizer.zero_grad()                    # 3a. clear last round's corrections
        loss.backward()                          # 3b. work out how to adjust every weight
        optimizer.step()                         # 4. adjust the weights a little

        if epoch % 50 == 0 or epoch == EPOCHS - 1:
            with torch.no_grad():
                val_loss = loss_fn(policy(x_val), y_val)
            print(f"epoch {epoch:03d} train loss {loss.item():.6f} val loss {val_loss.item():.6f}")

    torch.save(policy.state_dict(), output)
    print(f"Saved {output}")


if __name__ == "__main__":
    train()