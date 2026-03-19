from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dvrl.dvrl_loss import DvrlLoss


class TrajectoryValueEstimator(nn.Module):
    """
    A lightweight selection network for trajectory-level features.
    Outputs a probability in (0,1) for selecting / up-weighting a trajectory.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, layer_num: int = 3):
        super().__init__()
        assert layer_num >= 2
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(layer_num - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        layers += [nn.Linear(hidden_dim, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DvrlRlConfig:
    input_dim: int
    hidden_dim: int = 128
    layer_num: int = 3
    learning_rate: float = 1e-3
    epsilon: float = 1e-8
    threshold: float = 0.9


class DvrlRl:
    """
    RL-adapted DVRL:
    - estimate selection probabilities from trajectory feature vectors
    - sample binary selection mask and update the value estimator with REINFORCE-style loss
    """

    def __init__(self, cfg: DvrlRlConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)

        self.value_estimator = TrajectoryValueEstimator(
            input_dim=cfg.input_dim, hidden_dim=cfg.hidden_dim, layer_num=cfg.layer_num
        ).to(self.device)

        self.criterion = DvrlLoss(epsilon=cfg.epsilon, threshold=cfg.threshold)
        self.optimizer = optim.Adam(self.value_estimator.parameters(), lr=cfg.learning_rate)

    @torch.no_grad()
    def estimate(self, features: np.ndarray) -> np.ndarray:
        """
        features: [N, F] float32
        returns: probs [N] float32 in (0,1)
        """
        x = torch.tensor(features, dtype=torch.float32, device=self.device)
        p = self.value_estimator(x).squeeze(-1)
        return p.detach().cpu().numpy().astype(np.float32)

    def sample_selection(self, probs: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        probs = np.clip(probs, 0.0, 1.0)
        sel = rng.binomial(n=1, p=probs).astype(np.float32)
        return sel

    def update(self, probs: np.ndarray, selection: np.ndarray, reward: float) -> float:
        """
        Update value estimator with DvrlLoss.
        probs/selection are for the same set of trajectories (N,).
        """
        self.value_estimator.train()
        self.optimizer.zero_grad()

        est = torch.tensor(probs, dtype=torch.float32, device=self.device).view(-1, 1)
        sel = torch.tensor(selection, dtype=torch.float32, device=self.device).view(-1, 1)
        rew = torch.tensor([reward], dtype=torch.float32, device=self.device)

        loss = self.criterion(est, sel, rew)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu().item())

