"""Multi-future model. Run: python -m pytest tests -q"""
import os
import sys

import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.bundes import AGENTS, FUT, K, OBS, augment, kinematic, scene_errors
from benchmark.train_multifuture import joint_loss
from models.MultiFuture import MultiFuture


def scenes(B=3):
    torch.manual_seed(0)
    t = torch.arange(OBS + FUT).view(1, -1, 1, 1)
    return torch.randn(B, 1, AGENTS, 2) * 15 + torch.randn(B, 1, AGENTS, 2) * 0.3 * t


ROLES = [(1, "shared"), (5, "shared"), (5, "per_future")]


@pytest.mark.parametrize("slots,roles", ROLES)
def test_every_parameter_gets_a_finite_gradient(slots, roles):
    x = scenes()
    model = MultiFuture(dim=32, num_slots=slots, roles=roles)
    pred = model(x[:, :OBS])
    assert pred.shape == (3, K, FUT, AGENTS, 2)
    joint_loss(pred, x[:, OBS:], 0.1).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_training_starts_from_damped_velocity():
    x = scenes()
    pred = MultiFuture(dim=32).eval()(x[:, :OBS])
    assert (pred - kinematic(0.95)(x[:, :OBS])).abs().max() < 1.0


@pytest.mark.parametrize("slots,roles", ROLES)
def test_player_order_inside_a_team_does_not_matter(slots, roles):
    x = scenes()[:, :OBS]
    model = MultiFuture(dim=32, num_slots=slots, roles=roles).eval()
    order = torch.cat([torch.tensor([0]), 1 + torch.randperm(11), 12 + torch.randperm(11)])
    assert torch.allclose(model(x[:, :, order]), model(x)[:, :, :, order], atol=1e-3)


def test_roles_can_differ_between_futures():
    model = MultiFuture(dim=32, num_slots=5, roles="per_future").eval()
    model(scenes()[:, :OBS])
    attn = model.role_attention
    assert attn.shape == (3, K, 5, AGENTS - 1)
    assert torch.allclose(attn.sum(2), torch.ones(3, K, AGENTS - 1), atol=1e-5)
    assert not torch.allclose(attn[:, 0], attn[:, 1], atol=1e-4)


def test_ablations():
    x = scenes()[:, :OBS]
    model = MultiFuture(dim=32, velocity_anchor=False).eval()
    assert (model(x) - x[:, None, -1:]).abs().max() < 1.0  # starts from standing still
    model = MultiFuture(dim=32, mode_attention=False).eval()
    with torch.no_grad():
        a = model(x)
        model.mode_emb[1:] *= -1
        b = model(x)
    assert torch.allclose(a[:, 0], b[:, 0], atol=1e-4) and not torch.allclose(a[:, 1], b[:, 1], atol=1e-4)
    y = augment(x, "rotate")
    assert torch.equal(augment(x, "none"), x) and torch.equal(y.abs(), x.abs())


def test_loss_is_the_benchmark_metric():
    x = scenes()
    pred = x[:, None, OBS:] + torch.randn(3, K, FUT, AGENTS, 2)
    r = scene_errors(pred, x[:, OBS:])
    assert joint_loss(pred, x[:, OBS:], 0.0).item() == pytest.approx(r["sade_min"].mean().item(), rel=1e-5)


def test_augmentation_keeps_the_scene_geometry():
    x = scenes(64)
    y = augment(x)
    assert torch.allclose(y[:, :, 0].abs(), x[:, :, 0].abs())  # the ball stays in place 0
    gap = lambda s: (s[:, :, 1:] - s[:, :, :1]).norm(dim=-1).sort(-1).values
    assert torch.allclose(gap(y), gap(x), atol=1e-4)
    assert not torch.equal(x, y)
