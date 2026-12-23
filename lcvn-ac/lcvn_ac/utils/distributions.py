from collections import namedtuple
from typing import Union

import torch
from torch.distributions import Independent, Normal, OneHotCategoricalStraightThrough  # type: ignore
import torch.nn as nn

DiscState = namedtuple("DiscState", ["logit"])
ContState = namedtuple("ContState", ["mean", "std"])

State = Union[DiscState, ContState]


class Distribution:
    def __init__(self, **kwargs):
        self.dist = kwargs.get("dist")
        assert self.dist == "discrete" or self.dist == "continuous"
        if self.dist == "discrete":
            self.category_size = kwargs.get("category_size")
            self.class_size = kwargs.get("class_size")
        elif self.dist == "continuous":
            self.plan_features = int(kwargs.get("plan_features", 32))
            self.min_std = float(kwargs.get("min_std", 0.05))
            self.max_std = float(kwargs.get("max_std", 1.0))
            self.mean_scale = float(kwargs.get("mean_scale", 5.0))

    def get_dist(self, state):
        if self.dist == "discrete":
            shape = state.logit.shape
            logits = torch.reshape(state.logit, shape=(*shape[:-1], self.category_size, self.class_size))
            return Independent(OneHotCategoricalStraightThrough(logits=logits), 1)
        elif self.dist == "continuous":
            return Independent(Normal(state.mean, state.std), 1)

    def detach_state(self, state):
        if self.dist == "discrete":
            return DiscState(state.logit.detach())
        elif self.dist == "continuous":
            return ContState(state.mean.detach(), state.std.detach())

    def sample_latent_plan(self, distribution):
        sampled_plan = distribution.sample()
        if self.dist == "discrete":
            sampled_plan = torch.flatten(sampled_plan, start_dim=-2, end_dim=-1)
        return sampled_plan

    def build_state(self, hidden_size, plan_features):
        fc_state = []
        if self.dist == "discrete":
            fc_state += [nn.Linear(hidden_size, plan_features)]
        elif self.dist == "continuous":
            fc_state += [nn.Linear(hidden_size, 2 * plan_features)]
        return nn.Sequential(*fc_state)

    def forward_dist(self, x):
        if self.dist == "discrete":
            prior_logit = x
            state = DiscState(prior_logit)  # type: State
        elif self.dist == "continuous":
            mean_raw, std_raw = torch.chunk(x, 2, dim=-1)
            if self.mean_scale > 0.0:
                mean = self.mean_scale * torch.tanh(mean_raw / self.mean_scale)
            else:
                mean = mean_raw
            std = self.min_std + (self.max_std - self.min_std) * torch.sigmoid(std_raw)
            state = ContState(mean, std)
        return state
