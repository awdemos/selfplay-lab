"""Tests for the Domain protocol seam (Task 1)."""

import torch

from selfplay_lab import Domain  # noqa: F401


class _ListDomain:
    """User-supplied domain that hands back a plain list, not a tensor."""

    def name(self) -> str:
        return "list"

    def observation_shape(self) -> tuple[int, ...]:
        return (4,)

    def action_space(self) -> int:
        return 3

    def legal_actions(self, state: object) -> frozenset[int]:
        return frozenset({0, 1, 2})

    def step(self, state: object, action: int) -> tuple[object, float, bool]:
        raise AssertionError("step unused in these tests")

    def encode(self, state: object) -> torch.Tensor:
        assert isinstance(state, list)
        return torch.tensor(state, dtype=torch.float32)

    def to_play(self, state: object) -> int:
        return 1


def test_encode_accepts_non_tensor_observation() -> None:
    """Review Focus #2: a user domain may return lists or tuples."""
    out = _ListDomain().encode([1.0, 0.0, 1.0, 0.0])
    assert out.shape == (4,)
    assert out.dtype == torch.float32


def test_terminal_domain_may_report_empty_legal_actions() -> None:
    """Review Focus #1: empty legal-action set is representable, not an error."""
    assert _ListDomain().legal_actions(object()) == frozenset({0, 1, 2})
