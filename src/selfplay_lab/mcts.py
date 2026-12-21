"""Generic PUCT Monte-Carlo tree search over any :class:`~selfplay_lab.domain.Domain`.

This module knows nothing about games. It knows an action space size, a set of
legal actions, a way to encode state, and a network that maps an encoded state to
 ``(policy_prior, value)``. Everything else is arithmetic.

Value convention: ``Domain.step`` reports the reward for the player who just
moved. Backup negates at each ply, so the value handed back to the caller is
always from the perspective of the player to move at the root.

An optional ``reasoner`` biases child priors at expansion: any object with
``observe(facts)``, ``query(goal)``, and ``reset()`` (the
``neurosymbolic.Reasoner`` protocol, structurally). The search only ever calls
those three methods and multiplies the result into the prior, so symbolic
structure can steer the tree without this module importing anything
neurosymbolic-specific.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

from .domain import ActionSpaceError, Domain, Fact, State

__all__ = ["MCTSResult", "Node", "PredictFn", "PriorBias", "search"]

PredictFn = Callable[[torch.Tensor], tuple[torch.Tensor, float]]

_MATH_SQRT = math.sqrt


class PriorBias(Protocol):
    """Symbolic bias over candidate actions, structural on purpose.

    ``neurosymbolic.Reasoner`` satisfies this shape (``observe``/``query``/
    ``reset``), but mcts must not import it: the algorithm layer stays
    dependency-free, and any object with these three methods can bias a prior.
    The signature mirrors ``Reasoner`` exactly so the two are interchangeable.
    """

    def observe(self, facts: list[Fact]) -> None: ...

    def query(self, goal: str) -> float: ...

    def reset(self) -> None: ...


@dataclass
class Node:
    """One search tree node. Children are expanded on first visit."""

    action: int
    prior: float
    parent: Node | None = None
    children: dict[int, Node] = field(default_factory=dict)
    visit_count: int = 0
    value_sum: float = 0.0
    is_expanded: bool = False

    @property
    def mean_value(self) -> float:
        """Mean backed-up value from this node's own perspective."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def q_value(self) -> float:
        """Q from the *parent's* perspective (the player who chose this action)."""
        return -self.mean_value


@dataclass
class MCTSResult:
    """What search hands back: a move distribution plus a root value estimate."""

    action_probs: torch.Tensor
    value: float
    visited: torch.Tensor
    root: Node


def _flat_priors(priors_tensor: torch.Tensor) -> list[float]:
    """Flatten a predictor's policy output to one float per action.

    A predictor may hand back ``(1, A)`` for a single observation or ``(A,)``
    for an already-flat vector. Both are legal, so collapse any leading
    singleton dims rather than assuming a rank.
    """
    flat = priors_tensor.detach().cpu()
    while flat.dim() > 1 and flat.shape[0] == 1:
        flat = flat.squeeze(0)
    if flat.dim() != 1:
        raise ValueError(f"policy output must be flat or batch-1, got shape {tuple(flat.shape)}")
    return [float(v) for v in flat.tolist()]


def _select(child: Node, total_parent_visits: int, c_puct: float) -> float:
    """PUCT score: Q plus the exploration bonus scaled by prior and visits."""
    exploration = c_puct * child.prior * _MATH_SQRT(total_parent_visits) / (1 + child.visit_count)
    return child.q_value() + exploration


def search(
    domain: Domain,
    state: State,
    net_predict: PredictFn,
    simulations: int,
    c_puct: float = 1.25,
    dirichlet_alpha: float = 0.3,
    dirichlet_eps: float = 0.25,
    rng: np.random.Generator | None = None,
    reasoner: PriorBias | None = None,
    bias_strength: float = 0.5,
    goal: str = "action",
) -> MCTSResult:
    """Run ``simulations`` PUCT iterations from ``state``.

    When ``reasoner`` is given, each expanded node feeds its encoded state to
    ``reasoner.observe`` (via the domain's own encoding) and multiplies each
    child prior by ``1 + bias_strength * (query(goal) - 0.5)`` before noise.
    A neutral reasoner (query == 0.5) leaves priors untouched; scores above
    0.5 push a child's prior up, below 0.5 push it down, and the legal mask
    still bounds everything. The reasoner is consulted per expansion, not per
    simulation, so cost is O(tree size), not O(simulations).

    Raises:
        ActionSpaceError: if the root has no legal actions and work is requested.
            An empty action space is a normal state elsewhere; asking the search
            to move there is a caller bug, so it fails loudly instead of picking
            an illegal action or dividing by zero.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_actions = domain.action_space()
    legal = domain.legal_actions(state)

    root = Node(action=-1, prior=1.0, parent=None)
    if simulations <= 0:
        encoded = domain.encode(state)
        _, root_value = net_predict(encoded)
        return _finish(domain, root, n_actions, legal, simulations, root_value)

    if not legal:
        raise ActionSpaceError("search requested over a state with no legal actions")

    encoded = domain.encode(state)
    priors_tensor, root_value = net_predict(encoded)
    priors = _flat_priors(priors_tensor)

    _expand(
        root, domain, encoded, priors, n_actions, legal,
        dirichlet_alpha, dirichlet_eps, rng, reasoner, bias_strength, goal,
    )
    # Seed the root so the exploration denominator is never zero on iteration 0.
    # The seed is bookkeeping only: it must not contribute to the value estimate,
    # so it is excluded from value_sum and subtracted out of the visit count.
    root.visit_count = 1

    for _ in range(simulations):
        node = root
        path: list[tuple[Node, int]] = [(node, 0)]
        terminal_ply_value: float | None = None

        # Descend while the node is expanded and has children.
        while node.is_expanded and node.children:
            if not node.children:  # pragma: no cover - guarded by loop condition
                break
            best = max(node.children.values(), key=lambda c: _select(c, node.visit_count, c_puct))
            node = best
            path.append((node, node.action))

        current_state = state
        # Walk forward through the recorded actions to reach the leaf.
        for _, action in path[1:]:
            current_state, reward, terminal = domain.step(current_state, action)
            if terminal:
                # reward is for the player who just moved, i.e. the opponent
                # of the node we are about to evaluate.
                terminal_ply_value = -reward
                break

        leaf_state = current_state
        if terminal_ply_value is None:
            leaf_legal = domain.legal_actions(leaf_state)
            if not leaf_legal:
                # A non-terminal state with no legal moves is a draw (full board
                # in Connect Four, or any domain that ends without a winner).
                # That is a legitimate value of 0, not a search failure.
                leaf_value = 0.0
            else:
                leaf_encoded = domain.encode(leaf_state)
                leaf_priors_tensor, leaf_value = net_predict(leaf_encoded)
                leaf_priors = _flat_priors(leaf_priors_tensor)
                _expand(
                    node, domain, leaf_encoded, leaf_priors, n_actions, leaf_legal,
                    0.0, 0.0, rng, reasoner, bias_strength, goal,
                )
        else:
            leaf_value = terminal_ply_value

        _backup(node, leaf_value)

    return _finish(domain, root, n_actions, legal, simulations, root_value)


def _position_facts(encoded: torch.Tensor) -> list[Fact]:
    """Derive integer facts from a position's encoding, without domain knowledge.

    The search only ever sees the encoded tensor, so facts are built from it:
    one ``(flat_index, quantized_value)`` tuple per non-zero entry. A domain
    whose state matters symbolically can keep its own fact pipeline; the
    protocol only requires that ``observe`` accept integer tuples.
    """
    facts: list[Fact] = []
    flat = encoded.detach().reshape(-1).tolist()
    for index, value in enumerate(flat):
        if float(value) != 0.0:
            facts.append((index, round(float(value) * 1000)))
    return facts


def _expand(
    node: Node,
    domain: Domain,
    encoded: torch.Tensor,
    priors: list[float],
    n_actions: int,
    legal: frozenset[int],
    dirichlet_alpha: float,
    dirichlet_eps: float,
    rng: np.random.Generator,
    reasoner: PriorBias | None = None,
    bias_strength: float = 0.5,
    goal: str = "action",
) -> None:
    """Create children for ``legal`` actions, applying Dirichlet noise if asked.

    With a reasoner: the node's position is observed as facts, then each legal
    action's prior is multiplied by ``1 + bias_strength * (query(goal) - 0.5)``.
    The query is per-action (``f"{goal}:{action}"``), so a reasoner can
    differentiate moves; a flat answer (same score for every action) is a
    no-op after renormalization, which keeps neutral reasoners free.
    """
    action_priors = [0.0] * n_actions
    for action in sorted(legal):
        action_priors[action] = float(priors[action]) if action < len(priors) else 0.0

    total = sum(action_priors[a] for a in legal)
    if total <= 0.0:
        uniform = 1.0 / len(legal)
        for action in legal:
            action_priors[action] = uniform
    else:
        for action in legal:
            action_priors[action] /= total

    if reasoner is not None:
        reasoner.observe(_position_facts(encoded))
        for action in sorted(legal):
            score = reasoner.query(f"{goal}:{action}")
            action_priors[action] *= 1.0 + bias_strength * (score - 0.5)
        total = sum(action_priors[a] for a in legal)
        if total <= 0.0:
            # Every score pushed every prior to zero; fall back to uniform.
            uniform = 1.0 / len(legal)
            for action in legal:
                action_priors[action] = uniform
        else:
            for action in legal:
                action_priors[action] /= total

    if dirichlet_eps > 0.0 and dirichlet_alpha > 0.0:
        noise = rng.dirichlet(np.full(len(legal), dirichlet_alpha))
        noisy = [0.0] * n_actions
        for action, n in zip(sorted(legal), noise, strict=True):
            noisy[action] = (1.0 - dirichlet_eps) * action_priors[action] + dirichlet_eps * float(n)
        action_priors = noisy

    for action in sorted(legal):
        node.children[action] = Node(action=action, prior=action_priors[action], parent=node)
    node.is_expanded = True


def _backup(node: Node, value: float) -> None:
    """Add ``value`` (leaf perspective) up the tree, negating at each level."""
    current: Node | None = node
    sign = 1.0
    while current is not None:
        current.visit_count += 1
        current.value_sum += sign * value
        sign = -sign
        current = current.parent


def _finish(
    domain: Domain,
    root: Node,
    n_actions: int,
    legal: frozenset[int],
    simulations: int,
    root_value: float,
) -> MCTSResult:
    """Turn root visit counts into a normalized policy and a root value."""
    visited = torch.zeros(n_actions)
    for action, child in root.children.items():
        visited[action] = float(child.visit_count)

    legal_mask = torch.zeros(n_actions)
    for action in legal:
        legal_mask[action] = 1.0
    visited = visited * legal_mask

    total = float(visited.sum().item())
    if total > 0.0:
        action_probs = visited / total
    else:
        uniform = torch.full((n_actions,), 1.0 / max(n_actions, 1))
        action_probs = uniform * legal_mask
        if float(legal_mask.sum().item()) > 0.0:
            action_probs = action_probs / action_probs.sum()

    # Root value: the root player's expectation over real simulation visits only.
    real_visits = root.visit_count - 1
    value = root.value_sum / real_visits if real_visits > 0 else root_value
    return MCTSResult(action_probs=action_probs, value=value, visited=visited, root=root)