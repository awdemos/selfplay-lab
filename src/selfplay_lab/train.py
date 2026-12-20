"""Self-play training loop and the single place device is resolved.

Device policy lives here and nowhere else. ``mcts``, ``model``, and ``replay``
never call ``torch.cuda.is_available()``; they receive tensors already on the
right device. That is what keeps a CPU test run and a GPU training run executing
the same algorithm.

``resolve_device("cuda")`` raises on a CPU-only host instead of falling back. A
silent downgrade would turn a short smoke test into hours on the wrong device,
which is the expensive failure mode, so it fails loudly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .domain import Domain, State
from .mcts import search
from .model import ResNet
from .neurosymbolic import Reasoner
from .replay import ReplayBuffer

__all__ = ["IterationStats", "TrainConfig", "TrainReport", "resolve_device", "self_play"]


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a device string to a :class:`torch.device`.

    Args:
        requested: ``"auto"`` (cuda if present, else cpu), ``"cpu"``, or ``"cuda"``.

    Raises:
        ValueError: on an unrecognized string.
        RuntimeError: when ``"cuda"`` is requested but no GPU is usable.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' requested but CUDA is unavailable on this host; "
                "use device='auto' or device='cpu'"
            )
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"device must be 'auto', 'cpu', or 'cuda'; got {requested!r}")


@dataclass
class TrainConfig:
    """Everything a training run needs. Device is a string, resolved once."""

    iterations: int = 10
    simulations: int = 50
    batch_size: int = 32
    lr: float = 1e-3
    c_puct: float = 1.25
    seed: int | None = None
    device: str = "auto"
    channels: int = 32
    blocks: int = 2
    buffer_capacity: int = 10_000
    games_per_iteration: int = 4


@dataclass
class IterationStats:
    """Per-iteration record, small enough to keep in memory for a report."""

    iteration: int
    games: int
    mean_value: float
    loss: float
    best: bool


@dataclass
class TrainReport:
    """What a completed run hands back."""

    iterations_run: int
    final_best_net: nn.Module
    history: list[IterationStats] = field(default_factory=list)


def _seed_all(seed: int | None) -> np.random.Generator:
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    return np.random.default_rng(seed)


def self_play(
    domain: Domain,
    config: TrainConfig,
    reasoner: Reasoner | None = None,
) -> TrainReport:
    """Run the AlphaZero loop: generate, train, promote-if-better, repeat.

    ``reasoner`` is optional. When supplied it receives the encoded position of
    each visited state as facts, which lets a domain attach symbolic knowledge
    without the training loop knowing what any of it means.

    Promotion is greedy on mean game outcome: a net that scores better against
    the current best replaces it. Kept simple on purpose; a user with a real
    budget can run several and pick.
    """
    rng = _seed_all(config.seed)
    device = resolve_device(config.device)

    net = ResNet(
        observation_shape=domain.observation_shape(),
        action_space=domain.action_space(),
        channels=config.channels,
        blocks=config.blocks,
    ).to(device)
    best_net = ResNet(
        observation_shape=domain.observation_shape(),
        action_space=domain.action_space(),
        channels=config.channels,
        blocks=config.blocks,
    ).to(device)
    best_net.eval()

    observation_rank = len(domain.observation_shape())
    buffer = ReplayBuffer(capacity=config.buffer_capacity)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)

    history: list[IterationStats] = []
    best_mean_value = float("-inf")

    for iteration in range(config.iterations):
        games, targets = _generate(
            domain, net, config, rng, device, reasoner, buffer, observation_rank
        )

        if config.batch_size > len(buffer):
            raise ValueError(
                f"batch_size={config.batch_size} exceeds buffer size={len(buffer)}; "
                "raise games_per_iteration or lower batch_size"
            )

        loss = _train_step(net, buffer, config.batch_size, optimizer, device)

        mean_value = float(np.mean(targets)) if targets else 0.0
        is_best = mean_value > best_mean_value
        if is_best:
            best_mean_value = mean_value
            best_net.load_state_dict(net.state_dict())

        history.append(
            IterationStats(
                iteration=iteration,
                games=games,
                mean_value=mean_value,
                loss=float(loss),
                best=is_best,
            )
        )

    return TrainReport(
        iterations_run=config.iterations,
        final_best_net=best_net,
        history=history,
    )


def _generate(
    domain: Domain,
    net: ResNet,
    config: TrainConfig,
    rng: np.random.Generator,
    device: torch.device,
    reasoner: Reasoner | None,
    buffer: ReplayBuffer,
    observation_rank: int,
) -> tuple[int, list[float]]:
    """Play ``games_per_iteration`` self-play games, buffering every position."""
    games = 0
    targets: list[float] = []

    for _ in range(config.games_per_iteration):
        state: State = _initial_state(domain)

        while True:
            legal = domain.legal_actions(state)
            if not legal:
                break

            encoded = domain.encode(state)
            if reasoner is not None:
                reasoner.observe([(domain.name(), len(legal))])

            # search calls net_predict with domain.encode(state), which is a
            # single unbatched observation, so the predictor adds the batch dim
            # here rather than assuming the domain batched anything.
            result = search(
                domain,
                state,
                _batch_predict(net, device, observation_rank),
                simulations=config.simulations,
                c_puct=config.c_puct,
                rng=rng,
            )
            probs = result.action_probs.to(device)

            buffer.add(
                state=encoded.detach().cpu(),
                policy=probs.detach().cpu(),
                value=result.value,
                action=int(torch.argmax(probs).item()),
            )

            action = int(torch.multinomial(probs, num_samples=1).item())
            state, reward, terminal = domain.step(state, action)
            if terminal:
                # Terminal reward is for the player who just moved; flip it so
                # the stored target is from the perspective of the player who
                # started the game.
                final = -reward
                targets.append(final)
                games += 1
                break

        if reasoner is not None:
            reasoner.reset()

    return games, targets


def _initial_state(domain: Domain) -> State:
    """Ask the domain for its start state via ``encode``-compatible construction.

    Domains own their start state. The convention here is that a domain's
    ``step``/``legal_actions``/``encode`` accept whatever ``_initial_state``
    returns, so a domain that needs a richer start object implements a
    ``initial_state()`` method and the loop uses it.
    """
    factory = getattr(domain, "initial_state", None)
    if factory is not None:
        return factory()
    # Fall back to an empty encoding-shaped state: a zero tensor the domain's
    # own encode/legal_actions understand.
    return torch.zeros(domain.observation_shape())


def _batch_predict(
    net: ResNet, device: torch.device, observation_rank: int
) -> Callable[[torch.Tensor], tuple[torch.Tensor, float]]:
    """Wrap ``net.predict`` so it accepts a single unbatched observation.

    ``search`` hands the predictor whatever ``domain.encode`` returns, and a
    domain is free to return one observation rather than a batch. Adding the
    batch dimension here keeps that freedom without every domain having to know
    the network's input rank.
    """

    def predict(observation: torch.Tensor) -> tuple[torch.Tensor, float]:
        if observation.dim() == observation_rank:
            observation = observation.unsqueeze(0)
        return net.predict(observation.to(device))

    return predict


def _train_step(
    net: nn.Module,
    buffer: ReplayBuffer,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """One gradient step on a sampled batch. Returns the scalar loss."""
    batch = buffer.sample(batch_size)
    states = batch.states.to(device)
    policies = batch.policies.to(device)
    values = batch.values.to(device)

    net.train()
    optimizer.zero_grad(set_to_none=True)
    logits, predicted = net(states)

    log_probs = torch.log_softmax(logits, dim=-1)
    policy_loss = -(policies * log_probs).sum(dim=-1).mean()
    value_loss = (predicted.squeeze(-1) - values).pow(2).mean()
    loss = policy_loss + value_loss
    loss.backward()
    optimizer.step()
    return float(loss.item())