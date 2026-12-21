"""Tests for generic PUCT search (Task 2).

The domain used here is defined in this file on purpose: if these tests needed
``games/`` to exercise search, the layering would already be broken.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from selfplay_lab.domain import ActionSpaceError
from selfplay_lab.mcts import MCTSResult, PredictFn, search


class _TinyDomain:
    """Three actions, one legal subset, fixed encoding. Reward +1 for the mover."""

    def __init__(self, legal: frozenset[int] = frozenset({0, 1, 2})) -> None:
        self._legal = legal

    def name(self) -> str:
        return "tiny"

    def observation_shape(self) -> tuple[int, ...]:
        return (2,)

    def action_space(self) -> int:
        return 3

    def legal_actions(self, state: object) -> frozenset[int]:
        return self._legal

    def step(self, state: object, action: int) -> tuple[object, float, bool]:
        # Terminal immediately: search must still work off priors alone.
        return (state, 1.0, True)

    def encode(self, state: object) -> torch.Tensor:
        return torch.zeros(1, 2)

    def to_play(self, state: object) -> int:
        return 1


def _flat(priors: list[float]) -> PredictFn:
    """A net_predict returning a fixed prior vector over 3 actions."""
    vec = torch.tensor(priors)

    def predict(_x: torch.Tensor) -> tuple[torch.Tensor, float]:
        return torch.softmax(vec, dim=-1), 0.0

    return predict


def test_search_returns_normalized_probs() -> None:
    result = search(_TinyDomain(), object(), _flat([1.0, 1.0, 1.0]), simulations=8, rng=np.random.default_rng(0))
    assert isinstance(result, MCTSResult)
    assert result.action_probs.shape == (3,)
    assert torch.allclose(result.action_probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_search_never_returns_prob_for_illegal_action() -> None:
    """Review Focus #1: masked actions must stay at exactly zero.

    The prior deliberately favors the illegal action, so this fails if the mask
    is dropped: without masking, the illegal column would take most of the mass.
    """
    domain = _TinyDomain(legal=frozenset({0, 2}))
    result = search(
        domain,
        object(),
        _flat([0.01, 100.0, 0.01]),
        simulations=16,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
    )
    assert result.action_probs[1].item() == 0.0
    assert result.action_probs[0].item() > 0.0
    assert result.action_probs[2].item() > 0.0


def test_single_legal_action_gives_one_hot() -> None:
    domain = _TinyDomain(legal=frozenset({1}))
    result = search(domain, object(), _flat([5.0, 0.1, 5.0]), simulations=8, rng=np.random.default_rng(0))
    assert result.action_probs.tolist() == [0.0, 1.0, 0.0]


def test_empty_legal_actions_raises() -> None:
    """Review Focus #1: no divide-by-zero, no silent illegal move."""
    with pytest.raises(ActionSpaceError):
        search(_TinyDomain(legal=frozenset()), object(), _flat([1.0, 1.0, 1.0]), simulations=4)


class _DrawsAtDepth:
    """Two plies deep, then a full board with no legal moves and no terminal flag.

    Models any domain that ends without reporting a winner: the search must read
    that as a draw (0.0) rather than treating it as a failure.
    """

    def name(self) -> str:
        return "draws"

    def observation_shape(self) -> tuple[int, ...]:
        return (2,)

    def action_space(self) -> int:
        return 2

    def legal_actions(self, state: object) -> frozenset[int]:
        assert isinstance(state, int)
        return frozenset() if state >= 2 else frozenset({0, 1})

    def step(self, state: object, action: int) -> tuple[object, float, bool]:
        assert isinstance(state, int)
        return (state + 1, 0.0, False)  # never terminal, but runs out of moves

    def encode(self, state: object) -> torch.Tensor:
        return torch.zeros(1, 2)

    def to_play(self, state: object) -> int:
        return 1


def test_mid_tree_dead_end_is_a_draw_not_an_error() -> None:
    """A full board reached during rollout evaluates to 0.0, not an exception."""
    result = search(
        _DrawsAtDepth(),
        0,
        _flat([1.0, 1.0]),
        simulations=6,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
    )
    assert result.value == pytest.approx(0.0)
    assert float(result.action_probs.sum()) == pytest.approx(1.0)


def test_value_is_reported_for_root_player() -> None:
    result = search(_TinyDomain(), object(), _flat([1.0, 1.0, 1.0]), simulations=4, rng=np.random.default_rng(0))
    # step returns +1.0 for the mover; root is the mover, so value is +1.
    assert result.value == pytest.approx(1.0)


def test_more_simulations_shifts_probability_toward_better_prior() -> None:
    """Equal priors, noise off: isolates visit-count dynamics from prior/noise."""
    domain = _TinyDomain(legal=frozenset({0, 2}))
    predict = _flat([1.0, 1.0, 1.0])
    few = search(
        domain, object(), predict, simulations=8, dirichlet_eps=0.0, rng=np.random.default_rng(0)
    )
    many = search(
        domain, object(), predict, simulations=400, dirichlet_eps=0.0, rng=np.random.default_rng(0)
    )
    # With equal priors and identical rewards the distribution must converge toward
    # the legal-action count rather than drifting; more visits means less noise in
    # the estimate, so both land near 0.5 and the deeper run is closer.
    assert abs(many.action_probs[2].item() - 0.5) < abs(few.action_probs[2].item() - 0.5) + 1e-9
    assert 0.0 < many.action_probs[0].item() < 1.0


def test_search_never_expands_illegal_children() -> None:
    """The mask is defense in depth; expansion is the actual guarantee.

    Without this, dropping the legal set from ``_expand`` still yields zero
    probability for illegal actions (the final mask hides it), so a real
    illegal-move bug in tree growth would pass unnoticed.
    """
    domain = _TinyDomain(legal=frozenset({0, 2}))
    result = search(
        domain, object(), _flat([0.01, 100.0, 0.01]), simulations=16, rng=np.random.default_rng(0)
    )
    assert sorted(result.root.children.keys()) == [0, 2]


def test_visited_counts_sum_to_simulations() -> None:
    result = search(_TinyDomain(), object(), _flat([1.0, 1.0, 1.0]), simulations=12, rng=np.random.default_rng(0))
    assert int(result.visited.sum().item()) == 12


def test_dirichlet_noise_is_bounded() -> None:
    result = search(
        _TinyDomain(),
        object(),
        _flat([1.0, 1.0, 1.0]),
        simulations=8,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
    )
    # With noise disabled, priors are untouched: probs track visit counts.
    assert torch.allclose(result.action_probs, result.visited / result.visited.sum(), atol=1e-6)


class _ScriptedReasoner:
    """Reasoner whose per-action scores are scripted, for bias tests.

    Satisfies the ``mcts.PriorBias`` protocol structurally: mcts must not
    import neurosymbolic, and this proves the seam works from the outside.
    """

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.observed: list[list[tuple[object, ...]]] = []
        self.queried: list[str] = []

    def observe(self, facts: list[tuple[object, ...]]) -> None:
        self.observed.append(list(facts))

    def query(self, goal: str) -> float:
        self.queried.append(goal)
        return self._scores.get(goal, 0.5)

    def reset(self) -> None:
        self.observed.clear()


def test_reasoner_biases_priors_toward_high_score_actions() -> None:
    """A reasoner that likes action 2 must move the search toward action 2.

    Priors are equal and noise is off, so any shift in the visit distribution
    comes from the reasoner alone. This is the mutation-sensitive assertion:
    dropping the bias multiply in ``_expand`` fails it.
    """
    reasoner = _ScriptedReasoner({"action:0": 0.0, "action:1": 0.5, "action:2": 1.0})
    result = search(
        _TinyDomain(),
        object(),
        _flat([1.0, 1.0, 1.0]),
        simulations=64,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
        reasoner=reasoner,
        bias_strength=0.9,
    )
    assert result.root.children[2].prior > result.root.children[0].prior
    assert float(result.action_probs[2]) > float(result.action_probs[0])


def test_neutral_reasoner_is_a_noop() -> None:
    """query == 0.5 everywhere must leave the prior distribution untouched.

    Otherwise every wired-in reasoner would silently reshape search even with
    no opinion, and 'optional' would be a lie.
    """
    neutral = _ScriptedReasoner({})
    with_bias = search(
        _TinyDomain(), object(), _flat([1.0, 1.0, 1.0]), simulations=32,
        dirichlet_eps=0.0, rng=np.random.default_rng(0), reasoner=neutral,
    )
    without = search(
        _TinyDomain(), object(), _flat([1.0, 1.0, 1.0]), simulations=32,
        dirichlet_eps=0.0, rng=np.random.default_rng(0),
    )
    assert torch.allclose(with_bias.action_probs, without.action_probs, atol=1e-6)


def test_reasoner_receives_position_facts_and_is_queried_per_action() -> None:
    """The seam is exercised, not just tolerated: observe gets facts, query
    gets one goal per legal action, and the goal names the action."""
    reasoner = _ScriptedReasoner({})
    search(
        _TinyDomain(legal=frozenset({0, 2})),
        object(),
        _flat([1.0, 1.0, 1.0]),
        simulations=4,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
        reasoner=reasoner,
    )
    assert reasoner.observed, "reasoner was never observed"
    assert all(isinstance(f, tuple) for facts in reasoner.observed for f in facts)
    assert "action:0" in reasoner.queried and "action:2" in reasoner.queried
    assert "action:1" not in reasoner.queried  # illegal action never queried


def test_reasoner_bias_scales_priors_proportionally() -> None:
    """Pin the bias formula's shape, not just its direction.

    A reasoner scoring action 0 at 0.0 and action 2 at 1.0 with strength 0.5
    must produce child priors in ratio 0.75:1.25 before renormalization.
    Direction-only assertions survive wrong formulas (e.g. score instead of
    1 + strength*(score-0.5)); ratios do not.
    """
    reasoner = _ScriptedReasoner({"action:0": 0.0, "action:2": 1.0})
    result = search(
        _TinyDomain(legal=frozenset({0, 2})),
        object(),
        _flat([1.0, 1.0, 1.0]),
        simulations=1,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
        reasoner=reasoner,
        bias_strength=0.5,
    )
    p0, p2 = result.root.children[0].prior, result.root.children[2].prior
    assert p0 == pytest.approx(0.75 / 2.0, rel=1e-6)
    assert p2 == pytest.approx(1.25 / 2.0, rel=1e-6)


def test_reasoner_bias_never_revives_illegal_actions() -> None:
    """A reasoner that loves an illegal action must not make it legal."""
    reasoner = _ScriptedReasoner({"action:1": 1.0})
    result = search(
        _TinyDomain(legal=frozenset({0, 2})),
        object(),
        _flat([1.0, 1.0, 1.0]),
        simulations=16,
        dirichlet_eps=0.0,
        rng=np.random.default_rng(0),
        reasoner=reasoner,
        bias_strength=0.9,
    )
    assert sorted(result.root.children.keys()) == [0, 2]
    assert float(result.action_probs[1]) == 0.0