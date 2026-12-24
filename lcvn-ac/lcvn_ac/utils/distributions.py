from collections import namedtuple

import torch
from torch.distributions import Independent, Normal  # type: ignore
import torch.nn as nn

ContState = namedtuple("ContState", ["mean", "std"])

State = ContState


class Distribution:
    def __init__(self, **kwargs):
        self.dist = kwargs.get("dist")
        assert self.dist == "continuous", f"Unsupported distribution type: {self.dist}"
        self.plan_features = int(kwargs.get("plan_features", 32))
        self.min_std = float(kwargs.get("min_std", 0.05))
        self.max_std = float(kwargs.get("max_std", 1.0))
        self.mean_scale = float(kwargs.get("mean_scale", 5.0))

    def get_dist(self, state):
        return Independent(Normal(state.mean, state.std), 1)

    def detach_state(self, state):
        return ContState(state.mean.detach(), state.std.detach())

    def sample_latent_plan(self, distribution):
        return distribution.sample()

    def build_state(self, hidden_size, plan_features):
        return nn.Sequential(nn.Linear(hidden_size, 2 * plan_features))

    def forward_dist(self, x):
        mean_raw, std_raw = torch.chunk(x, 2, dim=-1)
        if self.mean_scale > 0.0:
            mean = self.mean_scale * torch.tanh(mean_raw / self.mean_scale)
        else:
            mean = mean_raw
        std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(std_raw)
        return ContState(mean, std)
