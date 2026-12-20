"""End-to-end acceptance: a trained network must beat a random player.

"Did it run" is not a result. This test trains on a small budget and then measures
the outcome against a uniform-random opponent. If the search, value backup, or
reward sign were wrong, the trained net would land at or below chance.
"""

from __future__ import annotations

import pytest
import torch

from selfplay_lab.games import ConnectFour
from selfplay_lab.model import ResNet
from selfplay_lab.train import TrainConfig, self_play

GAMES = 24


def _play_games(net: ResNet, games: int, seed: int) -> tuple[int, int, int]:
    """Play ``games`` games with ``net`` as player 1 vs uniform-random player 2.

    Returns (net_wins, losses, draws). Roles are swapped in half the games so a
    net that only understands one side cannot pass by luck.
    """
    generator = torch.Generator().manual_seed(seed)
    game = ConnectFour()
    wins = losses = draws = 0

    for index in range(games):
        net_is_player_one = index % 2 == 0
        state = game.initial_state()
        while True:
            legal = sorted(game.legal_actions(state))
            if not legal:
                break
            to_move = game.to_play(state)
            if (to_move == 1) == net_is_player_one:
                encoded = game.encode(state).unsqueeze(0)
                # The trained net may live on an accelerator; feed it tensors
                # on the same device it was built for.
                policy, _ = net.predict(encoded.to(next(net.parameters()).device))
                probs = policy[0]
                masked = torch.zeros_like(probs)
                for col in legal:
                    masked[col] = probs[col]
                if float(masked.sum()) <= 0:
                    choice = legal[0]
                else:
                    dist = masked / masked.sum()
                    if dist.is_cuda:
                        choice = int(torch.multinomial(dist, 1).item())
                    else:
                        choice = int(
                            torch.multinomial(dist, 1, generator=generator).item()
                        )
            else:
                choice = legal[
                    int(torch.randint(len(legal), (1,), generator=generator).item())
                ]
            state, _reward, _was_terminal = game.step(state, choice)

        winner = game.winners(state)
        if winner == 0:
            draws += 1
        elif winner == 1:
            if net_is_player_one:
                wins += 1
            else:
                losses += 1
        else:
            if net_is_player_one:
                losses += 1
            else:
                wins += 1

    return wins, losses, draws


@pytest.mark.slow
def test_trained_network_beats_random_player() -> None:
    """The real acceptance criterion for this library."""
    domain = ConnectFour()
    config = TrainConfig(
        iterations=3,
        simulations=25,
        batch_size=16,
        games_per_iteration=8,
        lr=3e-3,
        channels=16,
        blocks=1,
        seed=0,
        device="cpu",
    )
    report = self_play(domain, config)
    wins, losses, draws = _play_games(report.final_best_net, GAMES, seed=1234)

    assert wins + losses + draws == GAMES
    # Must not be worse than chance. A correct pipeline clears this comfortably;
    # a sign-flipped value head or a broken legal mask would lose most games.
    assert wins > losses, f"trained net did not beat random: {wins}W-{losses}L-{draws}D"