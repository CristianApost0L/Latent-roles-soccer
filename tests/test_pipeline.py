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
from scripts.preprocess import build_windows, fill_short_gaps, load_dfl
from scripts.trainer import evaluate, make_folds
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
    # A different slot in every scene is still collapse, although the batch uses all slots
    one_slot_per_scene = torch.eye(S).unsqueeze(2).expand(S, S, N)
    assert loss(one_slot_per_scene) > 0.99
    assert loss(balanced.expand(S, -1, -1)) < 1e-3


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

def test_dfl_loader(tmp_path):
    (tmp_path / "dfl").mkdir()
    (tmp_path / "dfl" / "X_match.xml").write_text(
        '<R><Team Role="guest"><Player PersonId="g1"/></Team><Team Role="home">'
        '<Player PersonId="h1"/><Player PersonId="hk" PlayingPosition="TW"/></Team></R>')
    lines = ['<PitchSize X="100.00" Y="68.00" />']

    def track(section, team, person, first, frames, ball=False):
        lines.append(f'<FrameSet GameSection="{section}" MatchId="X" TeamId="{team}" PersonId="{person}">')
        for i in frames:
            extra = f' BallPossession="1" BallStatus="{int(i < 50)}"' if ball else ""
            lines.append(f'<Frame N="{first + i}" T="t" X="{i * 0.04:.2f}" Y="-1.00" D="0" S="0" A="0" M="1"{extra}/>')
        lines.append("</FrameSet>")

    for section, first in (("firstHalf", 10000), ("secondHalf", 100000)):
        track(section, "referee", "r", first, range(100))
        track(section, "H", "hk", first, range(100))
        track(section, "H", "h1", first, range(100))
        track(section, "G", "g1", first, range(50, 100))  # enters late
        track(section, "BALL", "b", first, range(100), ball=True)
    (tmp_path / "dfl" / "X_positions.xml").write_text("\n".join(lines))
    pos, det, team, ball, period = load_dfl(str(tmp_path), "X")
    assert team.tolist() == [0, 1, 0]  # goalkeeper first
    assert (period == 1).sum() == (period == 2).sum() == 40
    # 1 m/s on a 100 m pitch is 1.05 m/s once scaled to 105 m, at every frame
    assert np.allclose(np.diff(pos[:40, 0, 0]) * 10, 1.05, atol=1e-3)
    assert np.isnan(pos[:20, 1]).all() and np.isfinite(pos[20:40, 1]).all()
    assert np.isfinite(ball[:20]).all() and np.isnan(ball[20:40]).all()

def test_folds_are_disjoint_complete_and_mix_sources():
    groups = [[f"s{i}" for i in range(10)], ["m0", "m1"], [f"d{i}" for i in range(7)]]
    folds = make_folds(groups, 5, seed=42)
    assert sorted(sum(folds, [])) == sorted(sum(groups, []))
    assert all(3 <= len(f) <= 4 for f in folds)
    assert all(any(n[0] == "d" for n in f) and any(n[0] == "s" for n in f) for f in folds)


def test_single_slot_ablation_trains():
    x, ball, _ = linear_scene()
    model = RolFor_SlotAttention(hidden_dim=32, num_slots=1)
    loss = model(x, ball).square().mean() + model.get_aux_loss()
    loss.backward()
    assert torch.isfinite(loss)
