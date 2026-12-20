"""Tests for the bounded replay buffer (Task 4)."""

from __future__ import annotations

import torch

import pytest

from selfplay_lab.replay import ReplayBuffer


def _add(buf: ReplayBuffer, n: int, offset: int = 0) -> None:
    for i in range(n):
        buf.add(
            state=torch.full((2,), float(i + offset)),
            policy=torch.full((3,), 1.0 / 3.0),
            value=0.5,
            action=i % 3,
        )


def test_empty_buffer_rejects_sample() -> None:
    """Review Focus #4: no silent empty batch."""
    with pytest.raises(ValueError, match="empty"):
        ReplayBuffer(capacity=8).sample(1)


def test_batch_larger_than_buffer_rejects() -> None:
    buf = ReplayBuffer(capacity=8)
    _add(buf, 4)
    with pytest.raises(ValueError, match="only 4"):
        buf.sample(5)


def test_len_tracks_adds_and_capacity() -> None:
    buf = ReplayBuffer(capacity=4)
    _add(buf, 3)
    assert len(buf) == 3
    _add(buf, 5)  # overflows a capacity-4 buffer
    assert len(buf) == 4


def test_overflow_keeps_most_recent() -> None:
    """Eviction must be oldest-first, not arbitrary."""
    buf = ReplayBuffer(capacity=3)
    _add(buf, 5)  # states 0..4 -> survivors should be 2,3,4
    batch = buf.sample(3)
    assert sorted(batch.states[:, 0].tolist()) == [2.0, 3.0, 4.0]


def test_sample_returns_requested_batch_size() -> None:
    buf = ReplayBuffer(capacity=16)
    _add(buf, 16)
    batch = buf.sample(6)
    assert batch.states.shape == (6, 2)
    assert batch.policies.shape == (6, 3)
    assert batch.values.shape == (6,)
    assert batch.actions.shape == (6,)


def test_sample_without_replacement_is_distinct() -> None:
    """Review Focus #4: no duplicate indices sneaking into one batch."""
    buf = ReplayBuffer(capacity=32)
    _add(buf, 32)
    seen: set[tuple[float, ...]] = set()
    for _ in range(20):
        batch = buf.sample(8)
        key = tuple(sorted(batch.states[:, 0].tolist()))
        assert len(key) == 8, f"duplicate rows in batch: {key}"
        seen.add(key)
    # 20 draws of 8-from-32 must not all collapse to one ordering.
    assert len(seen) > 1


def test_sampled_values_and_actions_match_stored_rows() -> None:
    buf = ReplayBuffer(capacity=8)
    for i in range(8):
        buf.add(torch.full((2,), float(i)), torch.full((3,), float(i)), float(i), i % 3)
    batch = buf.sample(4)
    for row in range(4):
        v = batch.values[row].item()
        assert batch.states[row, 0].item() == v
        assert batch.actions[row].item() == int(v) % 3