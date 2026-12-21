"""Tests for the self-play training loop and device resolution (Task 5)."""

from __future__ import annotations

import warnings

import pytest
import torch

from selfplay_lab import train as train_mod
from selfplay_lab.model import ResNet
from selfplay_lab.train import (
    TrainConfig,
    device_diagnostics,
    preferred_device,
    resolve_device,
    self_play,
    warn_on_fallback,
)


class _FlipDomain:
    """Two-action domain where the first action always wins immediately.

    Rewards are reported for the player who just moved (+1), which is the
    convention the algorithm layers depend on. Review Focus #3 turns on this:
    a net trained here must learn that action 0 is good, in the mover's
    perspective, not in some absolute frame.
    """

    def name(self) -> str:
        return "flip"

    def observation_shape(self) -> tuple[int, ...]:
        return (1, 1, 2)

    def action_space(self) -> int:
        return 2

    def legal_actions(self, state: object) -> frozenset[int]:
        return frozenset() if state == "done" else frozenset({0, 1})

    def step(self, state: object, action: int) -> tuple[object, float, bool]:
        return ("done", 1.0, True)

    def encode(self, state: object) -> torch.Tensor:
        vector = [1.0, 0.0] if state == "done" else [0.0, 1.0]
        return torch.tensor([vector], dtype=torch.float32).unsqueeze(0)

    def to_play(self, state: object) -> int:
        return 1


def test_resolve_device_auto_returns_a_device() -> None:
    device = resolve_device("auto")
    assert isinstance(device, torch.device)


def test_resolve_device_cpu_is_cpu() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_resolve_device_cuda_raises_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review Focus #6: never silently degrade cuda -> cpu."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="[Cc][Uu][Dd][Aa]"):
        resolve_device("cuda")


def test_resolve_device_cuda_works_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cuda").type == "cuda"


def test_resolve_device_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="device"):
        resolve_device("tpu")


def test_preferred_device_prefers_cuda_over_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """NVIDIA wins whenever torch can actually see it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert preferred_device().type == "cuda"


def test_preferred_device_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None:
        monkeypatch.setattr(mps, "is_available", lambda: False, raising=False)
    assert preferred_device().type == "cpu"


def test_auto_resolves_to_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"


def test_warn_on_fallback_when_gpu_present_but_torch_blind(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exact state of a +cpu torch build on an NVIDIA box.

    This is the failure the warning exists for: the user asked for auto, got CPU,
    and would otherwise never know why their run is slow.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_mod, "has_nvidia_driver", lambda: True)
    with pytest.warns(UserWarning, match="NVIDIA GPU is present"):
        assert warn_on_fallback("auto", torch.device("cpu")) is True


def test_warn_on_fallback_silent_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_mod, "has_nvidia_driver", lambda: False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert warn_on_fallback("auto", torch.device("cpu")) is False


def test_warn_on_fallback_silent_when_explicit_cpu() -> None:
    """Asking for cpu is a choice, not a fallback; no warning needed."""
    assert warn_on_fallback("cpu", torch.device("cpu")) is False


def test_device_diagnostics_mentions_driver_level_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_mod, "has_nvidia_driver", lambda: True)
    assert "NVIDIA GPU present at driver level" in device_diagnostics()


def test_cuda_error_message_carries_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_mod, "has_nvidia_driver", lambda: True)
    with pytest.raises(RuntimeError, match="driver level"):
        resolve_device("cuda")


def test_self_play_warns_but_completes_on_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GPU-present host still trains on CPU, it just says so."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train_mod, "has_nvidia_driver", lambda: True)
    with pytest.warns(UserWarning, match="NVIDIA GPU is present"):
        report = self_play(
            _FlipDomain(), TrainConfig(iterations=1, simulations=4, batch_size=2, seed=0)
        )
    assert report.iterations_run == 1


def test_self_play_runs_and_reports_history() -> None:
    config = TrainConfig(iterations=2, simulations=4, batch_size=2, seed=0)
    report = self_play(_FlipDomain(), config)
    assert report.iterations_run == 2
    assert len(report.history) == 2
    assert isinstance(report.final_best_net, ResNet)


def test_self_play_is_reproducible_under_seed() -> None:
    config = TrainConfig(iterations=1, simulations=4, batch_size=2, seed=42)
    a = self_play(_FlipDomain(), config)
    b = self_play(_FlipDomain(), config)
    assert a.history[0].mean_value == b.history[0].mean_value


def test_history_records_policy_and_value_stats() -> None:
    report = self_play(
        _FlipDomain(), TrainConfig(iterations=1, simulations=4, batch_size=2, seed=0)
    )
    stats = report.history[0]
    assert -1.0 <= stats.mean_value <= 1.0
    assert stats.games >= 1
    assert stats.loss >= 0.0


def test_value_target_matches_winner_perspective() -> None:
    """Review Focus #3: the stored target is the game-starter's outcome.

    ``_FlipDomain.step`` reports +1 for whoever just moved. The root player is
    also the one who moved first, so the game-starter perspective is the negation
    of the terminal reward: -1. Asserting +1 here would mean the loop forgot to
    flip, which is exactly the mirror-image bug this test exists to catch.
    """
    report = self_play(
        _FlipDomain(), TrainConfig(iterations=1, simulations=6, batch_size=2, seed=0)
    )
    assert report.history[0].mean_value == pytest.approx(-1.0, abs=1e-6)


class _SpyReasoner:
    """Records everything the training loop hands it, answers nothing."""

    def __init__(self) -> None:
        self.observed: list[list[tuple[object, ...]]] = []
        self.queried: list[str] = []

    def observe(self, facts: list[tuple[object, ...]]) -> None:
        self.observed.append(list(facts))

    def query(self, goal: str) -> float:
        self.queried.append(goal)
        return 0.5

    def reset(self) -> None:
        self.observed.clear()


def test_self_play_wires_reasoner_into_search() -> None:
    """The README claim, pinned: a supplied reasoner actually steers search.

    Dropping ``reasoner=reasoner`` from the ``search`` call in ``_generate``
    fails this: the spy is only observed and queried if the search consults it.
    """
    spy = _SpyReasoner()
    report = self_play(
        _FlipDomain(),
        TrainConfig(iterations=1, simulations=4, batch_size=2, seed=0),
        reasoner=spy,
    )
    assert report.iterations_run == 1
    assert spy.observed, "search never fed the reasoner a position"
    assert spy.queried, "search never asked the reasoner about an action"
    assert all(goal.startswith("action:") for goal in spy.queried)