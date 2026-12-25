"""Regression tests for the bugs found in the original pipeline. Run: python -m pytest tests -q"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.RolFor_OrderNN import RolFor_OrderNN
from models.RolFor_Physics_Formation import RolFor_Physics_Formation
from models.RolFor_SlotAttention import RolFor_SlotAttention
from scripts.augmentations import augment_batch
from scripts.preprocess import build_windows, fill_short_gaps
from scripts.trainer import evaluate
from train import MODELS


def linear_scene(B=3, T=60, P=6, N=22):
    """Players moving at constant speed; positions in normalised units."""
    torch.manual_seed(0)
    start = torch.rand(B, 1, N, 2) * 0.4 - 0.2
    vel = torch.randn(B, 1, N, 2) * 0.002
    t = torch.arange(T + P * 10).view(1, -1, 1, 1)
    path = start + vel * t
    return path[:, :T], path[:, :T, 0] * 0.5, path[:, T + 9::10]


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_backward_with_default_arguments(name):
    x, ball, y = linear_scene()
    model = MODELS[name](hidden_dim=32)
    pred = model(x, ball, temperature=1.0, noise_factor=1.0)
    assert pred.shape == y.shape
    pred.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", list(MODELS))
def test_training_starts_from_small_displacements(name):
    x, ball, _ = linear_scene()
    pred = MODELS[name](hidden_dim=32).eval()(x, ball)
    assert (pred - x[:, -1:]).norm(dim=-1).mean() * 105 < 20


def test_physics_prior_uses_one_second_steps():
    x, ball, y = linear_scene()
    model = RolFor_Physics_Formation(hidden_dim=32).eval()  # residual head starts at zero
    assert torch.allclose(model(x, ball), y, atol=1e-4)


def test_ordernn_always_returns_a_permutation():
    x, ball, _ = linear_scene()
    _, P, _ = RolFor_OrderNN(hidden_dim=32).eval()(x, ball, return_permutation=True)
    assert (P.sum(1) == 1).all() and (P.sum(2) == 1).all()


def test_slot_model_is_deterministic_and_players_differ_with_flat_attention():
    x, ball, _ = linear_scene()
    model = RolFor_SlotAttention(hidden_dim=32).eval()
    a = model(x, ball)
    assert torch.equal(a, model(x, ball))
    moved, attn = model(x, ball, temperature=1e6, return_attention=True)
    assert torch.allclose(attn, torch.full_like(attn, 1 / attn.shape[1]), atol=1e-4)
    assert (moved[:, -1] - x[:, -1]).std(dim=1).min() > 1e-4


def test_assignment_loss_ranks_solutions():
    S, N = 11, 22
    balanced = torch.eye(S).repeat(1, N // S).unsqueeze(0)
    one_slot = torch.zeros(1, S, N)
    one_slot[:, 0] = 1
    flat = torch.full((1, S, N), 1 / S)
    loss = RolFor_SlotAttention._assignment_loss
    assert loss(balanced) < 1e-3
    assert loss(one_slot) > 0.99 and loss(flat) > 0.99


def test_metric_is_isotropic():
    split = {"players": torch.zeros(4, 60, 22, 2), "ball": torch.zeros(4, 60, 2),
             "target_players": torch.zeros(4, 6, 22, 2)}
    for axis in (0, 1):
        offset = torch.zeros(2)
        offset[axis] = 1 / 105
        ade, fde = evaluate(lambda x, b: x[:, -1:].expand(-1, 6, -1, -1) + offset, split, "cpu")
        assert ade == pytest.approx(1.0, abs=1e-4) and fde == pytest.approx(1.0, abs=1e-4)


def test_augmentation_keeps_input_and_target_aligned():
    x, ball, y = linear_scene(B=64)
    ax, _, ay = augment_batch(x, ball, y, noise_prob=0.0, rotation_prob=1.0)
    # On a straight path the target follows from the last two frames, before and after
    assert torch.allclose(ay[:, 0], ax[:, -1] + 10 * (ax[:, -1] - ax[:, -2]), atol=1e-4)
    nx, _, _ = augment_batch(x, ball, y, flip_prob=0.0, rotation_prob=0.0, noise_prob=1.0)
    assert (nx - x).std() * 105 == pytest.approx(0.03, rel=0.05)


def test_long_gaps_are_not_filled():
    track = np.arange(40, dtype=np.float32)[:, None].repeat(2, 1)
    want = track.copy()
    track[5:9] = np.nan
    track[15:30] = np.nan
    out = fill_short_gaps(track)
    assert np.allclose(out[:15], want[:15])
    assert np.isnan(out[15:30]).all()


def test_windows_handle_halftime_substitutions_and_missing_targets():
    T, squad = 1200, 24  # 12 per team: the last player of each team is a substitute
    team = np.repeat([0, 1], 12)
    rng = np.random.default_rng(0)
    base = rng.uniform(-30, 30, (1, squad, 2))
    phase = np.arange(T)[:, None, None] * 0.05 + rng.uniform(0, 6, (1, squad, 1))
    pos = (base + 5 * np.concatenate([np.sin(phase), np.cos(phase)], -1)).astype(np.float32)
    pos[:300, [11, 23]] = np.nan   # substitutes enter at frame 300 ...
    pos[300:, [0, 12]] = np.nan    # ... replacing two starters
    pos[1000:] = np.nan            # tracking lost: no target after this frame
    period = np.where(np.arange(T) < 600, 1, 2)
    ball = np.zeros((T, 2), np.float32)
    ball[:, 0] = np.arange(T) * 0.01  # passes through the centre spot
    keep, _ = build_windows(pos, np.ones((T, squad), bool), team, ball, period)
    starts = np.array(keep["start_frame"])
    ends = starts + 120
    assert len(starts) and np.isfinite(keep["target_players"]).all()
    assert not ((starts < 300) & (ends > 300)).any()
    assert not ((starts < 600) & (ends > 600)).any()
    assert ends.max() <= 1000
    assert (starts < 300).any() and (starts >= 300).any() and (starts >= 600).any()
