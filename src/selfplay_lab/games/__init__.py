"""Reference domains.

The only package in the library that knows what a game is. Adding a domain here
never requires touching the search, model, replay, or training layers.
"""

from __future__ import annotations

from .connect_four import ConnectFour, ConnectFourState

__all__ = ["ConnectFour", "ConnectFourState"]