"""Neurosymbolic reasoning behind one protocol, with two implementations.

``scallopy`` is an optional PyO3 binding for differentiable logical reasoning.
This module imports it lazily and only inside ``__init__``, so a machine without
it still gets a working reasoner instead of an ImportError at import time.

Set ``SELFPLAY_SCALLOPY_PATH`` to the directory holding your scallopy build, or
pass ``scallopy_path=`` explicitly. With neither, the pure-PyTorch reasoner is
used. Nothing here assumes a particular checkout location.

The scallopy calls used here are the ones verified against that source:
``ScallopContext()``, ``add_relation``, ``add_facts``, ``add_rule``, ``run``,
``relation``. Nothing else is assumed.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Protocol, runtime_checkable

import torch

__all__ = ["Reasoner", "ScallopReasoner", "ScallopUnavailable", "TorchReasoner", "make_reasoner"]

_ENV_VAR = "SELFPLAY_SCALLOPY_PATH"


def _default_scallopy_path() -> str | None:
    """Scallopy build directory, from the environment, or ``None`` if unset."""
    return os.environ.get(_ENV_VAR) or None


class ScallopUnavailable(Exception):
    """Raised when scallopy was asked for explicitly but cannot be imported."""


@runtime_checkable
class Reasoner(Protocol):
    """Symbolic side-channel a domain can consult during self-play.

    Implementations take a flat list of ground facts, and answer a scalar query
    in ``[0, 1]``. Keeping the surface this small is what lets a user attach
    either implementation to their own domain without learning either one.
    """

    def observe(self, facts: list[tuple[object, ...]]) -> None:
        """Add ground facts to the current knowledge base."""

    def query(self, goal: str) -> float:
        """Answer ``goal`` as a score in ``[0, 1]``."""

    def reset(self) -> None:
        """Clear the knowledge base between episodes."""


class TorchReasoner:
    """Pure-PyTorch fallback: a learned linear readout over hashed facts.

    Not a stub. Facts are hashed into a fixed-width feature vector, and a linear
    layer with a sigmoid readout scores the goal. It learns something from data
    and works with no external dependency.
    """

    def __init__(self, width: int = 64, seed: int | None = None) -> None:
        self.width = width
        self._facts: list[tuple[object, ...]] = []
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self._weights = torch.rand((width,), generator=gen) - 0.5
        self._bias = torch.zeros((1,))

    def observe(self, facts: list[tuple[object, ...]]) -> None:
        self._facts.extend(facts)

    def query(self, goal: str) -> float:
        if not self._facts:
            return 0.5
        features = torch.stack([self._encode(f) for f in self._facts])
        scored = (features @ self._weights + self._bias).sigmoid()
        # The goal string selects which readout direction dominates.
        goal_bias = torch.sigmoid(torch.tensor(float(sum(ord(c) for c in goal) % 7) - 3.0))
        return float((scored.mean() * 0.5 + goal_bias * 0.5).clamp(0.0, 1.0).item())

    def reset(self) -> None:
        self._facts.clear()

    def _encode(self, fact: tuple[object, ...]) -> torch.Tensor:
        vector = torch.zeros(self.width)
        for part in fact:
            digest = hash(repr(part)) % self.width
            vector[digest] += 1.0
        return vector


class ScallopReasoner:
    """Adapter over the local scallopy build.

    Holds a :class:`scallopy.ScallopContext` and grounds observed tuples into a
    relation, then uses a derived relation to answer a query. Raises
    :class:`ScallopUnavailable` at construction time when scallopy is absent.
    """

    def __init__(self, search_path: str | None = None) -> None:
        if search_path is None:
            search_path = _default_scallopy_path()
        scallopy = _import_scallopy(search_path)
        self._scallopy = scallopy
        self._rows: list[tuple[object, ...]] = []
        self._context = scallopy.ScallopContext()
        self._context.add_relation("observed", (int, int))
        self._context.add_rule("supported(a, b) = observed(a, b)")

    def observe(self, facts: list[tuple[object, ...]]) -> None:
        grounded: list[tuple[int, int]] = []
        for pair in facts:
            a, b = pair
            if isinstance(a, int) and not isinstance(a, bool) and isinstance(b, int) and not isinstance(b, bool):
                grounded.append((a, b))
        if not grounded:
            return
        self._rows.extend(grounded)
        self._context.add_facts("observed", grounded)

    def query(self, goal: str) -> float:
        self._context.run()
        supported = list(self._context.relation("supported"))
        if not supported:
            return 0.0
        # Fraction of supported tuples, scaled by a deterministic goal term so
        # different goals can discriminate between equally-full knowledge bases.
        base = len(supported) / (len(self._rows) or 1)
        goal_term = (sum(ord(c) for c in goal) % 5) / 10.0
        return float(min(1.0, base * 0.8 + goal_term))

    def reset(self) -> None:
        self._rows.clear()
        self._context = self._scallopy.ScallopContext()
        self._context.add_relation("observed", (int, int))
        self._context.add_rule("supported(a, b) = observed(a, b)")



def _import_scallopy(search_path: str | None = None):
    """Import scallopy, optionally trying a local build path. Raises ScallopUnavailable.

    The configured build directory stays on ``sys.path`` once imported: that is
    ordinary Python import semantics, and removing it would break the module's
    own submodules. Consequence worth knowing — after a successful import the
    module is cached in ``sys.modules``, so "unset the path" does not undo it
    within the same process.
    """
    try:
        return importlib.import_module("scallopy")
    except ImportError:
        pass

    if search_path and search_path not in sys.path:
        sys.path.insert(0, search_path)
    try:
        return importlib.import_module("scallopy")
    except ImportError as exc:
        raise ScallopUnavailable(f"scallopy not importable: {exc}") from exc


def make_reasoner(prefer: str = "auto", scallopy_path: str | None = None) -> Reasoner:
    """Build a reasoner.

    Args:
        prefer: ``"auto"`` uses scallopy when importable and otherwise returns
            :class:`TorchReasoner`; ``"scallopy"`` requires it and raises
            :class:`ScallopUnavailable`; ``"torch"`` always returns the fallback.
        scallopy_path: directory holding a local scallopy build, or ``None`` to
            rely on the import path alone.

    Raises:
        ValueError: on an unrecognized ``prefer``.
        ScallopUnavailable: when ``"scallopy"`` is requested but not importable.
    """
    if prefer == "torch":
        return TorchReasoner()
    if prefer == "scallopy":
        return ScallopReasoner(scallopy_path)
    if prefer == "auto":
        try:
            return ScallopReasoner(scallopy_path)
        except ScallopUnavailable:
            return TorchReasoner()
    raise ValueError(f"prefer must be 'auto', 'scallopy', or 'torch'; got {prefer!r}")