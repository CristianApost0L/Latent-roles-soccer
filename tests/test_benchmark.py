"""Benchmark metrics and splits. Run: python -m pytest tests -q"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.bundes import AGENTS, FUT, K, OBS, evaluate, kinematic, load_scenes, rotate_half_turn, scene_errors


def test_scene_metrics_choose_one_future_for_everybody():
    # Future 0 is perfect for agent 0 only, future 1 for all the others: no future is perfect for the scene
    gt = torch.zeros(1, FUT, AGENTS, 2)
    pred = torch.zeros(1, 2, FUT, AGENTS, 2)
    pred[0, 0, :, 1:, 0] = 3.0
    pred[0, 1, :, 0, 0] = 3.0
    r = scene_errors(pred, gt)
    assert r["ade_min"].item() == 0 and r["fde_min"].item() == 0
    assert r["sade_min"].item() == pytest.approx(3 / AGENTS)
    assert r["sade_avg"].item() == pytest.approx(1.5) and r["ade_avg"].item() == pytest.approx(1.5)


def test_evaluate_weights_scenes_not_batches():
    scenes = torch.randn(5, OBS + FUT, AGENTS, 2)
    sample = kinematic(0.9)
    a, b = evaluate(sample, scenes, batch_size=2), evaluate(sample, scenes, batch_size=5)
    assert all(a[k] == pytest.approx(b[k], rel=1e-5) for k in a)


def test_constant_velocity_is_exact_on_linear_motion():
    t = torch.arange(OBS + FUT).view(1, -1, 1, 1)
    scenes = torch.randn(3, 1, AGENTS, 2) * 20 + torch.randn(3, 1, AGENTS, 2) * t
    assert evaluate(kinematic(1.0), scenes)["sfde_min"] < 1e-3


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    n = {"train": 500, "test": 120}
    for split, size in n.items():
        np.save(tmp_path / f"{split}.npy", rng.normal(size=(size, OBS + FUT, AGENTS, 2)))
    np.savez(tmp_path / "scene_index.npz", train_match=np.arange(500) % 4, test_match=np.arange(120) % 4)
    return tmp_path


def rows(x):
    return {r.numpy().tobytes() for r in x}


@pytest.mark.parametrize("kwargs", [{}, {"protocol": "match", "test_match": 2}])
def test_splits_are_disjoint_and_complete(data_dir, kwargs):
    s = load_scenes(data_dir, **kwargs)
    assert sum(len(v) for v in s.values()) == 620
    assert len(rows(s["train"]) | rows(s["val"]) | rows(s["test"])) == 620


def test_official_test_set_is_untouched(data_dir):
    test = load_scenes(data_dir)["test"].numpy()
    assert np.array_equal(test, np.load(data_dir / "test.npy").astype(np.float32))


def test_moflow_conversion_round_trip():
    pytest.importorskip("easydict")
    from types import SimpleNamespace
    from benchmark.train_moflow import future_displacement, make_sampler
    scenes = torch.randn(2, OBS + FUT, AGENTS, 2) * 10
    y = future_displacement(scenes)
    cfg = SimpleNamespace(fut_traj_min=y.min().item(), fut_traj_max=y.max().item())
    norm = (y - cfg.fut_traj_min) / (cfg.fut_traj_max - cfg.fut_traj_min) * 2 - 1
    oracle = SimpleNamespace(sample=lambda data, num_trajs: (norm.flatten(2).unsqueeze(1).expand(-1, K, -1, -1),))
    r = scene_errors(make_sampler(oracle, cfg)(scenes[:, :OBS]), scenes[:, OBS:])
    assert max(v.max().item() for v in r.values()) < 1e-3
    assert torch.equal(rotate_half_turn(scenes)[2:], -scenes)


def test_causaltraj_conversion_round_trip():
    pytest.importorskip("yaml")
    from types import SimpleNamespace
    from benchmark.train_causaltraj import FROM_CAUSAL, TO_CAUSAL, make_sampler, sequence_features
    past = torch.randn(2, OBS, AGENTS, 2) * 10
    assert torch.equal(past[:, :, TO_CAUSAL][:, :, FROM_CAUSAL], past)
    x = sequence_features(past[:, :, TO_CAUSAL], 2.0)
    assert torch.allclose(x[:, 1:, -1, 2:] * 2.0, past[:, 1:, 0] - past[:, :-1, 0], atol=1e-5)  # ball is last

    # A model that repeats the last displacement must continue every agent in a straight line
    class Repeat:
        def __call__(self, x, return_cache):
            cache = {"past_encoder_cache": {"z": torch.zeros(len(x) * AGENTS, 1, OBS)}}
            return x[..., 2:].unsqueeze(2), x[:, :, 0, :1], x[..., :3].unsqueeze(2), cache

        def generate(self, x, cache):
            assert len(cache["past_encoder_cache"]["z"]) == len(x) * AGENTS
            return x[..., 2:].unsqueeze(2), x[:, :, 0, :1], x[..., :3].unsqueeze(2)

    prob = SimpleNamespace(sample_mog_block2d=lambda mu, log_pi, cov, S, eps: (mu, None))
    out = make_sampler(Repeat(), prob, 2.0, 0.001)(past)
    assert out.shape == (2, K, FUT, AGENTS, 2)
    assert torch.allclose(out[:, 0], kinematic(1.0, frames=1)(past)[:, 0], atol=1e-2)
