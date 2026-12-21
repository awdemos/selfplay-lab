"""The Domain protocol: the only seam between game-specific code and the algorithm.

The library never inspects a domain's state. ``State`` is opaque to every module
except the domain implementation itself, which is what lets a user supply their
own game, their own data, or a multi-agent driver without touching the search,
model, or training code.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

__all__ = ["ActionSpaceError", "Domain", "Fact", "State"]

#: One ground fact handed to a reasoner: a tuple of scalars, e.g. ``(3, 1000)``.
#: Shared by the search (which derives facts from encodings) and any
#: ``Reasoner`` implementation, so the two signatures can never drift.
Fact = tuple[object, ...]


class State(Protocol):
    """Opaque domain state. The library treats this as an uninterpreted value."""


class ActionSpaceError(Exception):
    """Raised when the search cannot make progress over a domain's action space."""


@runtime_checkable
class Domain(Protocol):
    """What a user implements to bring their own game, data, or MAS to the library.

    Conventions the algorithm layers rely on:

    * ``step`` returns the reward **for the player who just moved**, in ``{+1, 0, -1}``
      for a decisive result and ``0.0`` for neither win nor loss. Search negates it
      per ply, so callers never have to think about perspective again downstream.
    * ``legal_actions`` may legitimately return an empty frozenset at a terminal
      state; that is a normal signal, not an error.
    * ``encode`` may receive whatever ``step`` handed back. It is responsible for
      turning that into a tensor; nothing upstream converts for it.
    """

    def name(self) -> str:
        """Short human-readable domain name, used in logs and artifact names."""

    def observation_shape(self) -> tuple[int, ...]:
        """Shape of a single encoded observation, e.g. ``(2, 6, 7)``."""

    def action_space(self) -> int:
        """Size of the action space. Actions are integers in ``[0, action_space)``."""

    def legal_actions(self, state: State) -> frozenset[int]:
        """Actions permitted in ``state``. Empty at terminal states."""

    def step(self, state: State, action: int) -> tuple[State, float, bool]:
        """Apply ``action``; return ``(next_state, reward_for_mover, terminal)``."""

    def encode(self, state: State) -> torch.Tensor:
        """Tensor-encode ``state`` for the network, from the mover's perspective."""

    def to_play(self, state: State) -> int:
        """Which player is to move in ``state``."""