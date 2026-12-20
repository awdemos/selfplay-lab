"""Connect Four as a reference :class:`~selfplay_lab.domain.Domain`.

Six-by-seven, standard rules: gravity applies, first to line up four wins,
board-full is a draw. Small enough to prove optimality, which is what makes it a
useful reference domain rather than a demo.

State is a tuple ``(cells, to_move)`` where ``cells`` is a flat tuple of length
``rows * cols`` holding 0 (empty), 1, or 2.
"""

from __future__ import annotations

import torch

__all__ = ["ConnectFour", "ConnectFourState"]

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# Connect Four's state, as a concrete type. ``domain.State`` stays opaque to the
# library on purpose, but this module owns the shape, so it can be precise here
# and let type checkers see through it.
ConnectFourState = tuple[tuple[int, ...], int]


class ConnectFour:
    """Standard Connect Four. Actions are column indices ``0..cols-1``."""

    def __init__(self, rows: int = 6, cols: int = 7) -> None:
        if rows < 4 or cols < 4:
            raise ValueError(f"rows and cols must be at least 4, got ({rows}, {cols})")
        self.rows = rows
        self.cols = cols

    # --- Domain protocol -------------------------------------------------

    def name(self) -> str:
        return "connect_four"

    def observation_shape(self) -> tuple[int, ...]:
        # Two planes (own pieces, opponent pieces), from the mover's view.
        return (2, self.rows, self.cols)

    def action_space(self) -> int:
        return self.cols

    def initial_state(self) -> ConnectFourState:
        return (tuple([0] * (self.rows * self.cols)), 1)

    def legal_actions(self, state: ConnectFourState) -> frozenset[int]:
        cells, _ = state
        return frozenset(c for c in range(self.cols) if cells[(self.rows - 1) * self.cols + c] == 0)

    def step(self, state: ConnectFourState, action: int) -> tuple[ConnectFourState, float, bool]:
        cells, to_move = state
        if not 0 <= action < self.cols:
            raise IndexError(f"column {action} out of range for {self.cols} columns")

        row = self._drop_row(cells, action)
        if row is None:
            raise ValueError(f"column {action} is full")

        board = list(cells)
        board[row * self.cols + action] = to_move
        next_cells = tuple(board)

        winner = self.winners((next_cells, to_move))
        if winner is not None:
            # Winner is 1 or 2; report the reward for the player who just moved.
            reward = 1.0 if winner == to_move else -1.0
            return ((next_cells, 3 - to_move), reward, True)

        if 0 not in next_cells:
            return ((next_cells, 3 - to_move), 0.0, True)

        return ((next_cells, 3 - to_move), 0.0, False)

    def encode(self, state: ConnectFourState) -> torch.Tensor:
        cells, to_move = state
        opponent = 3 - to_move
        grid = torch.zeros((2, self.rows, self.cols), dtype=torch.float32)
        for index, value in enumerate(cells):
            row, col = divmod(index, self.cols)
            if value == to_move:
                grid[0, row, col] = 1.0
            elif value == opponent:
                grid[1, row, col] = 1.0
        return grid

    def to_play(self, state: ConnectFourState) -> int:
        return state[1]

    # --- Game rules (exported for tests, not part of the protocol) -------

    def winners(self, state: ConnectFourState) -> int | None:
        """``1``/``2`` for a winner, ``0`` for a full board, ``None`` if ongoing."""
        cells, _ = state
        for row in range(self.rows):
            for col in range(self.cols):
                value = cells[row * self.cols + col]
                if value == 0:
                    continue
                for d_row, d_col in _DIRECTIONS:
                    end_row = row + 3 * d_row
                    end_col = col + 3 * d_col
                    if not (0 <= end_row < self.rows and 0 <= end_col < self.cols):
                        continue
                    if all(
                        cells[(row + k * d_row) * self.cols + (col + k * d_col)] == value
                        for k in range(4)
                    ):
                        return int(value)
        if 0 not in cells:
            return 0
        return None

    def _drop_row(self, cells: tuple[int, ...], col: int) -> int | None:
        """Lowest empty row in ``col``, or ``None`` when the column is full."""
        for row in range(self.rows - 1, -1, -1):
            if cells[row * self.cols + col] == 0:
                return row
        return None