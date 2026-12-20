"""Tests for the residual policy/value network and MuZero heads (Task 3)."""

from __future__ import annotations

import torch

from selfplay_lab.model import MuZeroNet, ResNet


def _net(action_space: int = 7) -> ResNet:
    return ResNet(observation_shape=(2, 6, 7), action_space=action_space, channels=8, blocks=1)


def test_forward_shapes() -> None:
    net = _net()
    x = torch.zeros(4, 2, 6, 7)
    policy_logits, value = net(x)
    assert policy_logits.shape == (4, 7)
    assert value.shape == (4, 1)


def test_value_is_bounded_to_unit_interval() -> None:
    torch.manual_seed(0)
    net = _net()
    _, value = net(torch.randn(16, 2, 6, 7) * 10)
    assert bool((value.abs() <= 1.0).all())


def test_predict_returns_softmaxed_policy_and_float_value() -> None:
    torch.manual_seed(0)
    net = _net()
    policy, value = net.predict(torch.zeros(3, 2, 6, 7))
    assert isinstance(value, float)
    assert policy.shape == (3, 7)
    assert torch.allclose(policy.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert -1.0 <= value <= 1.0


def test_predict_is_deterministic_under_seed() -> None:
    def build() -> ResNet:
        torch.manual_seed(1234)
        return _net()

    x = torch.randn(2, 2, 6, 7)
    a = build().predict(x)
    b = build().predict(x)
    assert torch.equal(a[0], b[0])
    assert a[1] == b[1]


def test_trunk_output_has_channels_width() -> None:
    """The trunk keeps spatial dims and widens to the configured channel count."""
    net = ResNet(observation_shape=(2, 6, 7), action_space=7, channels=8, blocks=1)
    out = net.trunk(torch.zeros(1, 2, 6, 7))
    assert out.shape == (1, 8, 6, 7)


def test_policy_head_uses_action_space_not_channel_count() -> None:
    """Guards the classic bug: conv output channels leaking into the policy width."""
    net = ResNet(observation_shape=(2, 6, 7), action_space=3, channels=8, blocks=1)
    logits, _ = net(torch.zeros(1, 2, 6, 7))
    assert logits.shape == (1, 3)


def test_muzero_step_returns_reward_value_policy() -> None:
    """Latent must be latent_channels wide: dynamics consumes latent + action_space."""
    torch.manual_seed(0)
    net = MuZeroNet(observation_shape=(2, 6, 7), action_space=7, channels=8, blocks=1, latent_channels=16)
    latent, _, _, _ = net.initial_inference(torch.zeros(2, 2, 6, 7))
    reward, value, policy = net.step(latent, action=torch.tensor([0, 3]))
    assert reward.shape == (2,)
    assert value.shape == (2,)
    assert policy.shape == (2, 7)
    assert bool((value.abs() <= 1.0).all())
    assert torch.allclose(policy.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_muzero_initial_inference_shape() -> None:
    torch.manual_seed(0)
    net = MuZeroNet(observation_shape=(2, 6, 7), action_space=7, channels=8, blocks=1)
    latent, reward, value, policy = net.initial_inference(torch.zeros(2, 2, 6, 7))
    assert latent.shape[0] == 2
    assert reward.shape == (2,)
    assert value.shape == (2,)
    assert policy.shape == (2, 7)