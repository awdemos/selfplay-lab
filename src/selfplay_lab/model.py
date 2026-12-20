"""Policy/value networks: a residual trunk plus heads, and MuZero-shaped heads.

Kept deliberately small. The point of this library is that a user can train
something on a laptop in minutes and see whether their domain rewards the right
moves; scale is the user's decision, not a default baked in here.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

__all__ = ["MuZeroNet", "MuZeroPrediction", "ResNet"]


class _ResidualBlock(nn.Module):
    """Two 3x3 convs with a skip connection. Shape-preserving by construction."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(x + out)


class ResNet(nn.Module):
    """AlphaZero-style network: shared trunk, policy head, value head.

    ``forward`` returns unbounded policy logits and a ``tanh``-squeezed value so
    the training loss can use cross-entropy directly on logits.
    """

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_space: int,
        channels: int = 32,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(observation_shape) != 3:
            raise ValueError(f"observation_shape must be (C, H, W), got {observation_shape}")
        if action_space <= 0:
            raise ValueError(f"action_space must be positive, got {action_space}")

        self.observation_shape = observation_shape
        self.action_space = action_space
        in_channels, height, width = observation_shape

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[_ResidualBlock(channels) for _ in range(blocks)])

        # Both heads squeeze to 2 channels, then flatten the whole spatial map.
        # The flatten width depends on H*W, so derive it rather than hardcoding.
        head_width = 2 * height * width

        # Policy head: 1x1 conv to per-action scores, then flatten to a linear layer.
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.policy_fc = nn.Linear(head_width, action_space)

        # Value head: same flatten, two linear layers, tanh output.
        self.value_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.value_fc1 = nn.Linear(head_width, 16)
        self.value_fc2 = nn.Linear(16, 1)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        """Shared representation, same shape as the input's channel dim."""
        return self.blocks(self.stem(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)

        p = torch.relu(self.policy_conv(z)).flatten(1)
        policy_logits = self.policy_fc(p)

        v = torch.relu(self.value_conv(z)).flatten(1)
        value = torch.tanh(self.value_fc2(torch.relu(self.value_fc1(v))))
        return policy_logits, value

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Softmaxed policy and a python float value. This is what MCTS consumes."""
        was_training = self.training
        self.eval()
        try:
            policy_logits, value = self.forward(x)
            policy = torch.softmax(policy_logits, dim=-1)
            first_value = float(value.reshape(-1)[0].item())
        finally:
            self.train(was_training)
        return policy, first_value


class MuZeroPrediction(NamedTuple):
    """One MuZero step result: scalar reward, scalar value, policy distribution."""

    reward: torch.Tensor
    value: torch.Tensor
    policy: torch.Tensor


class MuZeroNet(nn.Module):
    """MuZero heads over a shared latent representation.

    Latent states are ``(B, channels, H, W)`` like the trunk output; the dynamics
    function operates in that space so a user can swap in their own model-based
    rollout without touching the search.
    """

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_space: int,
        channels: int = 32,
        blocks: int = 2,
        latent_channels: int = 16,
    ) -> None:
        super().__init__()
        if len(observation_shape) != 3:
            raise ValueError(f"observation_shape must be (C, H, W), got {observation_shape}")

        self.observation_shape = observation_shape
        self.action_space = action_space
        self.latent_channels = latent_channels
        _latent_h, _latent_w = observation_shape[1], observation_shape[2]

        self.representation = nn.Sequential(
            nn.Conv2d(observation_shape[0], latent_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(),
            *[_ResidualBlock(latent_channels) for _ in range(blocks)],
        )
        self.dynamics = nn.Sequential(
            nn.Conv2d(latent_channels + action_space, latent_channels, kernel_size=1),
            nn.ReLU(),
        )
        # Prediction head squeezes to 2 channels then flattens; width is 2*H*W.
        self.prediction = nn.Sequential(
            nn.Conv2d(latent_channels, 2, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        pred_width = 2 * _latent_h * _latent_w
        self.reward_fc = nn.Linear(pred_width, 1)
        self.value_fc = nn.Linear(pred_width, 1)
        self.policy_fc = nn.Linear(pred_width, action_space)

    def _heads(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.prediction(latent)
        reward = self.reward_fc(z).squeeze(-1)
        value = torch.tanh(self.value_fc(z)).squeeze(-1)
        policy = torch.softmax(self.policy_fc(z), dim=-1)
        return reward, value, policy

    def initial_inference(self, observation: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Encode a raw observation into a latent plus its first prediction."""
        latent = self.representation(observation)
        reward, value, policy = self._heads(latent)
        return latent, reward, value, policy

    def step(self, latent: torch.Tensor, action: torch.Tensor) -> MuZeroPrediction:
        """Predict the next latent's reward, value, and policy given ``action``."""
        batch = latent.shape[0]
        height, width = latent.shape[-2], latent.shape[-1]

        # Broadcast the one-hot action to (B, action_space, H, W) so it can be
        # concatenated with the latent. repeat (not expand) because dynamics is
        # a conv and needs a real, contiguous channel dim.
        one_hot = torch.zeros(batch, self.action_space, device=latent.device, dtype=latent.dtype)
        one_hot.scatter_(1, action.reshape(-1, 1), 1.0)
        action_plane = one_hot[:, :, None, None].repeat(1, 1, height, width)

        combined = torch.cat([latent, action_plane], dim=1)
        next_latent = self.representation_next(combined)
        reward, value, policy = self._heads(next_latent)
        return MuZeroPrediction(reward=reward, value=value, policy=policy)

    def representation_next(self, combined: torch.Tensor) -> torch.Tensor:
        """Apply the dynamics function to a concatenated (latent, action) input."""
        return self.dynamics(combined)