from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class AtariAgent(nn.Module):

    def __init__(self, num_actions: int, channels: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(channels, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )
        self.actor = layer_init(nn.Linear(512, num_actions), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1.0)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float()
        if x.shape[-1] in (1, 4) and x.shape[1] not in (1, 4):
            x = x.permute(0, 3, 1, 2)
        return self.network(x / 255.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self._features(x)).squeeze(-1)

    def forward(self, x: torch.Tensor, action: torch.Tensor | None = None):
        hidden = self._features(x)
        logits = self.actor(hidden)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return (
            action,
            dist.log_prob(action),
            dist.entropy(),
            self.critic(hidden).squeeze(-1),
        )

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        return self.forward(x, action)

    @torch.no_grad()
    def act(self, x: torch.Tensor):
        hidden = self._features(x)
        logits = self.actor(hidden)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(self._features(x)).argmax(-1)
