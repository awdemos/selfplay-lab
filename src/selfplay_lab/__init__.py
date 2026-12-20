"""selfplay-lab: reusable AlphaZero/MuZero-style self-play RL.

The game is always someone else's. Implement :class:`~selfplay_lab.domain.Domain`
and hand it to :func:`~selfplay_lab.train.self_play`; the search, model, replay,
and training layers contain no domain knowledge.
"""

from __future__ import annotations

from .domain import ActionSpaceError, Domain, State

__version__ = "0.1.0"

__all__ = ["ActionSpaceError", "Domain", "State", "__version__"]