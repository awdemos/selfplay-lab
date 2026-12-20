"""Bounded replay buffer for self-play experience.

Fixed capacity, oldest-evicted-first. Sampling is without replacement so a batch
never contains the same experience twice, which matters because duplicate rows in
a small batch bias the value target toward whatever got duplicated.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

__all__ = ["Batch", "ReplayBuffer"]


@dataclass
class Batch:
    """A sampled mini-batch, stacked into tensors ready for the network."""

    states: torch.Tensor
    policies: torch.Tensor
    values: torch.Tensor
    actions: torch.Tensor


class ReplayBuffer:
    """Circular buffer of ``(state, policy, value, action)`` tuples."""

    def __init__(self, capacity: int = 10_000) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self._rows: deque[tuple[torch.Tensor, torch.Tensor, float, int]] = deque()

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, state: torch.Tensor, policy: torch.Tensor, value: float, action: int) -> None:
        """Append one experience, evicting the oldest when at capacity."""
        self._rows.append((state, policy, float(value), int(action)))
        if len(self._rows) > self.capacity:
            self._rows.popleft()

    def sample(self, batch_size: int) -> Batch:
        """Draw ``batch_size`` distinct rows.

        Raises:
            ValueError: if the buffer is empty or ``batch_size`` exceeds its length.
                Both are caller bugs worth failing on: an empty batch would train
                on nothing, and an over-large batch would silently repeat rows.
        """
        n = len(self._rows)
        if n == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if batch_size > n:
            raise ValueError(f"cannot sample {batch_size} rows from a buffer holding only {n}")

        index = torch.randperm(n)[:batch_size]
        rows = list(self._rows)
        picked = [rows[int(i)] for i in index.tolist()]

        states = torch.stack([p[0] for p in picked])
        policies = torch.stack([p[1] for p in picked])
        values = torch.tensor([p[2] for p in picked], dtype=torch.float32)
        actions = torch.tensor([p[3] for p in picked], dtype=torch.long)
        return Batch(states=states, policies=policies, values=values, actions=actions)