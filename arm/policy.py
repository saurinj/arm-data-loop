"""Policy network: (joint angles, target) → next joint step."""

import numpy as np
import torch
from torch import nn

from arm.expert import _shortest_delta

MAX_STEP_DEG = 5
REACH = 20


def features(state, target):
    """(N, 2) angles in degrees + (N, 2) target → (N, 6) network inputs."""
    state_rad = np.deg2rad(state)
    return np.column_stack([np.sin(state_rad), np.cos(state_rad), target / REACH])


def step_targets(state, action):
    """Expert's step, short way round, scaled to about -1..1 → (N, 2)."""
    return _shortest_delta(state, action) / MAX_STEP_DEG


class Policy(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.net(x)