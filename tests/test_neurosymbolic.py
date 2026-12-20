"""Tests for the neurosymbolic reasoner (Task 6)."""

from __future__ import annotations

import os
import subprocess
import sys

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


def test_scallopy_path_comes_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The library must not hardcode a checkout location.

    Checks both directions independent of whatever the ambient environment holds:
    unset means no path to try, set means that directory is what gets searched.
    """
    monkeypatch.delenv("SELFPLAY_SCALLOPY_PATH", raising=False)
    assert ns._default_scallopy_path() is None

    monkeypatch.setenv("SELFPLAY_SCALLOPY_PATH", "/nonexistent/scallop-build")
    assert ns._default_scallopy_path() == "/nonexistent/scallop-build"


def test_unset_scallopy_path_degrades_to_torch() -> None:
    """No configured build means 'auto' falls back rather than raising.

    Runs in a subprocess: scallopy import is cached in ``sys.modules`` for the
    life of a process, so clearing the variable here cannot undo an import the
    rest of the suite already performed.
    """
    code = (
        "import os; os.environ.pop('SELFPLAY_SCALLOPY_PATH', None);"
        "from selfplay_lab.neurosymbolic import make_reasoner;"
        "print(type(make_reasoner('auto')).__name__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "TorchReasoner"


_scallopy_path = os.environ.get("SELFPLAY_SCALLOPY_PATH")

try:
    _PROBE = ScallopReasoner(_scallopy_path)
    del _PROBE
    _SCALLOP_AVAILABLE = True
except ScallopUnavailable:
    _SCALLOP_AVAILABLE = False

_skip_without_scallop = pytest.mark.skipif(
    not _SCALLOP_AVAILABLE,
    reason="no scallopy build; set SELFPLAY_SCALLOPY_PATH to exercise the adapter",
)


@_skip_without_scallop
def test_scallop_reasoner_uses_verified_api() -> None:
    """Exercises only the scallopy calls verified against the source."""
    r = ScallopReasoner(_scallopy_path)
    assert isinstance(r, Reasoner)
    r.observe([(1, 2), (3, 4)])
    score = r.query("supported")
    assert 0.0 <= score <= 1.0
    r.reset()
    assert r.query("supported") == 0.0


@_skip_without_scallop
def test_scallop_reasoner_ignores_non_integer_facts() -> None:
    r = ScallopReasoner(_scallopy_path)
    r.observe([("a", "b"), (1, 2)])  # strings must not reach the int relation
    assert 0.0 <= r.query("supported") <= 1.0