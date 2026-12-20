"""Tests for the neurosymbolic reasoner (Task 6)."""

from __future__ import annotations

import pytest

import selfplay_lab.neurosymbolic as ns
from selfplay_lab.neurosymbolic import (
    Reasoner,
    ScallopReasoner,
    ScallopUnavailable,
    TorchReasoner,
    make_reasoner,
)


def test_torch_reasoner_query_in_unit_interval() -> None:
    r = TorchReasoner(seed=0)
    r.observe([(1, 2), (3, 4), (5, 6)])
    score = r.query("anything")
    assert 0.0 <= score <= 1.0


def test_torch_reasoner_empty_knowledge_is_neutral() -> None:
    assert TorchReasoner(seed=0).query("goal") == 0.5


def test_torch_reasoner_reset_clears_facts() -> None:
    r = TorchReasoner(seed=0)
    r.observe([(1, 2)])
    r.reset()
    assert r.query("goal") == 0.5


def test_torch_reasoner_is_deterministic_under_seed() -> None:
    def build() -> TorchReasoner:
        r = TorchReasoner(seed=7)
        r.observe([(1, 2), (3, 4)])
        return r

    assert build().query("x") == build().query("x")


@pytest.fixture
def no_scallopy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cut both routes to scallopy: the import and the local-build path.

    Patches ``importlib.import_module`` (what the module actually calls) rather
    than ``builtins.__import__``, which importlib does not route through.
    """
    real = ns.importlib.import_module

    def blocked(name: str, *args: object, **kwargs: object):
        if name == "scallopy":
            raise ImportError("blocked for test")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(ns.importlib, "import_module", blocked)


def test_make_reasoner_torch_never_raises(no_scallopy: None) -> None:
    """Review Focus #5, first half: explicit torch must not touch scallopy."""
    assert isinstance(make_reasoner("torch"), TorchReasoner)


def test_make_reasoner_auto_falls_back_when_scallopy_absent(no_scallopy: None) -> None:
    """Review Focus #5: the default path must degrade, not raise."""
    assert isinstance(make_reasoner("auto", scallopy_path=None), TorchReasoner)


def test_make_reasoner_scallopy_raises_when_absent(no_scallopy: None) -> None:
    with pytest.raises(ScallopUnavailable):
        make_reasoner("scallopy", scallopy_path=None)


def test_make_reasoner_rejects_unknown_preference() -> None:
    with pytest.raises(ValueError, match="prefer"):
        make_reasoner("tensorflow")


try:
    _PROBE = ScallopReasoner()
    del _PROBE
    _SCALLOP_AVAILABLE = True
except ScallopUnavailable:
    _SCALLOP_AVAILABLE = False

_skip_without_scallop = pytest.mark.skipif(
    not _SCALLOP_AVAILABLE, reason="scallopy not installed on this host"
)


@_skip_without_scallop
def test_scallop_reasoner_uses_verified_api() -> None:
    """Exercises only the scallopy calls verified against the local source."""
    r = ScallopReasoner()
    assert isinstance(r, Reasoner)
    r.observe([(1, 2), (3, 4)])
    score = r.query("supported")
    assert 0.0 <= score <= 1.0
    r.reset()
    assert r.query("supported") == 0.0


@_skip_without_scallop
def test_scallop_reasoner_ignores_non_integer_facts() -> None:
    r = ScallopReasoner()
    r.observe([("a", "b"), (1, 2)])  # strings must not reach the int relation
    assert 0.0 <= r.query("supported") <= 1.0