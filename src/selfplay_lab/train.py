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

import warnings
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

__all__ = [
    "IterationStats",
    "TrainConfig",
    "TrainReport",
    "device_diagnostics",
    "has_nvidia_driver",
    "preferred_device",
    "resolve_device",
    "self_play",
    "warn_on_fallback",
]


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a device string to a :class:`torch.device`.

    Accelerators are preferred, in this order: CUDA, then MPS (Apple GPU), then
    CPU. ``"auto"`` therefore uses a GPU whenever torch can see one and only
    falls back to CPU when it genuinely cannot.

    A fallback from ``"auto"`` is not silent: when an NVIDIA device is present at
    the driver level but torch cannot use it (classically a ``+cpu`` torch build
    on a GPU box), :func:`device_diagnostics` explains why, and ``warn_on_fallback``
    surfaces it. Falling back quietly is how a short smoke test turns into hours
    on the wrong device.

    Args:
        requested: ``"auto"`` (accelerators first, then cpu), ``"cpu"``, ``"cuda"``,
            or ``"mps"``.

    Raises:
        ValueError: on an unrecognized string.
        RuntimeError: when an explicit accelerator is requested but unusable.
    """
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='cuda' requested but CUDA is unavailable to this torch build: "
                f"{device_diagnostics()}"
            )
        return torch.device("cuda")
    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("device='mps' requested but MPS is unavailable on this host")
        return torch.device("mps")
    if requested == "auto":
        return preferred_device()
    raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'mps'; got {requested!r}")


def preferred_device() -> torch.device:
    """Best available device: CUDA, then MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def has_nvidia_driver() -> bool:
    """True when an NVIDIA GPU is visible to the driver, independent of torch.

    Deliberately does not consult torch: a ``+cpu`` build reports no CUDA at all,
    which is exactly the case where "is there a GPU here" needs another answer.
    """
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and bool(out.stdout.strip())


def device_diagnostics() -> str:
    """One-line explanation of what torch can see, for error messages and logs."""
    build = "cpu" if getattr(torch.version, "cuda", None) in (None, "") else torch.version.cuda
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except RuntimeError:  # pragma: no cover - defensive
            name = "unknown"
        return f"torch build cuda={build}, {torch.cuda.device_count()} device(s), first={name}"
    if has_nvidia_driver():
        return (
            f"torch build cuda={build}: NVIDIA GPU present at driver level but "
            "unusable by this torch build; install a CUDA-enabled torch"
        )
    return f"torch build cuda={build}, no NVIDIA device visible"


def warn_on_fallback(requested: str, device: torch.device) -> bool:
    """Emit a warning when ``"auto"`` landed on CPU despite an NVIDIA GPU.

    Returns True when it warned, so tests can assert the warning happened.
    """
    if requested != "auto" or device.type != "cpu" or not has_nvidia_driver():
        return False
    warnings.warn(
        f"Falling back to CPU although an NVIDIA GPU is present: {device_diagnostics()}",
        stacklevel=3,
    )
    return True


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
    reasoner_bias: float = 0.5
    """How strongly a wired-in reasoner biases search priors (0 disables)."""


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
    warn_on_fallback(config.device, device)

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
        if reasoner is not None:
            reasoner.reset()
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
                reasoner=reasoner,
                bias_strength=config.reasoner_bias,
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
    domain is free to return one observation rather than a batch. Two things are
    normalized here, and both matter once a GPU is in play:

    * the batch dimension is added when the observation is unbatched;
    * the tensor is moved to ``device``, because domains build encodings on CPU.

    The returned policy is moved back to CPU: the search tree and replay buffer
    are plain python/CPU structures, and keeping device traffic at this single
    boundary is what stops tensor/device mismatches from leaking inward.
    """

    def predict(observation: torch.Tensor) -> tuple[torch.Tensor, float]:
        if observation.dim() == observation_rank:
            observation = observation.unsqueeze(0)
        policy, value = net.predict(observation.to(device))
        return policy.detach().cpu(), value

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