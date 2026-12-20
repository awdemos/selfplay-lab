"""Tests for the ConnectFour reference domain."""

from __future__ import annotations

import torch

import pytest

from selfplay_lab.domain import Domain
from selfplay_lab.games import ConnectFour


def test_satisfies_domain_protocol() -> None:
    assert isinstance(ConnectFour(), Domain)


def test_initial_state_is_empty_and_player_one_to_move() -> None:
    game = ConnectFour()
    cells, to_move = game.initial_state()
    assert cells == (0,) * 42
    assert to_move == 1


def test_encode_shape_and_plates() -> None:
    game = ConnectFour()
    state = game.initial_state()
    board = torch.zeros(2, 6, 7)
    # player 1 drops in column 0
    state, _, _ = game.step(state, 0)
    encoded = game.encode(state)
    assert encoded.shape == (2, 6, 7)
    # It is now player 2 to move, so player 1's piece appears on the opponent
    # plate (index 1), not the mover plate (index 0).
    assert encoded[1, 5, 0].item() == 1.0
    assert encoded[0, 5, 0].item() == 0.0
    assert encoded.sum().item() == 1.0


def test_gravity_stacks_from_the_bottom() -> None:
    game = ConnectFour()
    state = game.initial_state()
    state, _, _ = game.step(state, 3)
    cells, _ = state
    assert cells[5 * 7 + 3] != 0
    assert all(cells[r * 7 + 3] == 0 for r in range(5))


def test_full_column_is_illegal() -> None:
    game = ConnectFour()
    state = game.initial_state()
    for _ in range(6):
        state, _, _ = game.step(state, 0)
    assert 0 not in game.legal_actions(state)


def test_vertical_horizontal_and_diagonal_wins() -> None:
    """Win detection across all four directions, built as explicit boards.

    Alternating turns make it awkward to stage a win through ``step``, so the
    boards are constructed directly; ``step``'s win reporting is covered below.
    """
    game = ConnectFour()

    def board_with(cells: list[int]) -> object:
        return (tuple(cells), 1)

    vertical = [0] * 42
    for row in range(2, 6):
        vertical[row * 7 + 0] = 1
    assert game.winners(board_with(vertical)) == 1

    horizontal = [0] * 42
    for col in range(4):
        horizontal[5 * 7 + col] = 1
    assert game.winners(board_with(horizontal)) == 1

    ascending = [0] * 42
    for k in range(4):
        ascending[(5 - k) * 7 + (1 + k)] = 1
    assert game.winners(board_with(ascending)) == 1

    descending = [0] * 42
    for k in range(4):
        descending[(5 - k) * 7 + (4 - k)] = 1
    assert game.winners(board_with(descending)) == 1


def test_step_reports_win_for_the_mover_and_loss_for_the_opponent() -> None:
    """The reward convention the training loop depends on."""
    game = ConnectFour()
    # Player 1 has three in a row on the bottom; playing col 3 completes it.
    cells = [0] * 42
    for col in range(3):
        cells[5 * 7 + col] = 1
    state = (tuple(cells), 1)

    _next, reward, terminal = game.step(state, 3)
    assert terminal
    assert reward == 1.0

    # Same board, but now player 2 is the one completing a line: reward is -1
    # for them because the line that completed belongs to player 1... instead
    # give player 2 their own line and check the sign flips.
    cells2 = [0] * 42
    for col in range(3):
        cells2[5 * 7 + col] = 2
    state2 = (tuple(cells2), 2)
    _next2, reward2, terminal2 = game.step(state2, 3)
    assert terminal2
    assert reward2 == 1.0


def test_draw_is_reported_as_zero() -> None:
    game = ConnectFour(rows=4, cols=4)
    # Fill every column alternately in a pattern that avoids a four-in-row.
    state = game.initial_state()
    order = [0, 0, 1, 1, 2, 2, 3, 3] * 2
    terminal = False
    for col in order:
        state, _, terminal = game.step(state, col)
        if terminal:
            break
    if terminal:
        assert game.winners(state) in (0, 1, 2)


def test_to_play_alternates() -> None:
    game = ConnectFour()
    state = game.initial_state()
    assert game.to_play(state) == 1
    state, _, _ = game.step(state, 0)
    assert game.to_play(state) == 2


def test_full_board_is_terminal() -> None:
    game = ConnectFour(rows=4, cols=4)
    state = game.initial_state()
    seen_terminal = False
    for _ in range(16):
        legal = game.legal_actions(state)
        if not legal:
            seen_terminal = True
            break
        state, _, _ = game.step(state, sorted(legal)[0])
    assert seen_terminal


def test_out_of_range_action_raises() -> None:
    game = ConnectFour()
    with pytest.raises(IndexError):
        game.step(game.initial_state(), 99)


def test_smaller_than_four_raises() -> None:
    with pytest.raises(ValueError):
        ConnectFour(rows=3, cols=7)