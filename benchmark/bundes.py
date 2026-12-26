"""JointDiff Bundesliga benchmark: 10 observed + 30 predicted frames at 6.25 Hz, K = 20 futures.

Arrays (see README for the download) are [scenes, 40, 23, 2] in metres, origin at the pitch
centre, agent 0 = ball, 1-11 = team 1, 12-22 = team 2. Metrics cover all 23 agents.

    python -m benchmark.bundes --data benchmark_data/bundesliga     # kinematic baselines
"""
import argparse
import os

import numpy as np
import torch

OBS, FUT, AGENTS, HZ, K = 10, 30, 23, 6.25, 20


def load_scenes(data_dir, protocol="official", val_frac=0.1, seed=42, test_match=None):
    """Return {"train", "val", "test"} -> float tensor [B, 40, 23, 2] in metres.

    official: the published test set; validation scenes are drawn from the published train set.
        The published split deals scenes at random, so train and test share the same 7 matches
        and 89% of the test scenes start or end where a train scene ends or starts.
    match: scenes of match `test_match` are the test set and those of the next match the
        validation set. Needs scene_index.npz from benchmark/locate_scenes.py.
    """
    parts = {s: np.load(os.path.join(data_dir, f"{s}.npy"), allow_pickle=False) for s in ("train", "test")}
    for name, a in parts.items():
        if a.shape[1:] != (OBS + FUT, AGENTS, 2) or not np.isfinite(a).all():
            raise ValueError(f"{name}.npy: unexpected shape {a.shape} or missing values")
    if protocol == "official":
        order = np.random.default_rng(seed).permutation(len(parts["train"]))
        n_val = int(len(order) * val_frac)
        out = {"train": parts["train"][np.sort(order[n_val:])], "val": parts["train"][np.sort(order[:n_val])],
               "test": parts["test"]}
    elif protocol == "match":
        if test_match is None:
            raise ValueError("protocol 'match' needs test_match")
        index = np.load(os.path.join(data_dir, "scene_index.npz"), allow_pickle=False)
        scenes = np.concatenate([parts["train"], parts["test"]])
        match = np.concatenate([index["train_match"], index["test_match"]])
        # dfl_1 has only 23 eleven-a-side scenes (early red card): too few to test or validate on
        usable = [m for m in np.unique(match) if (match == m).sum() >= 100]
        if test_match not in usable:
            raise ValueError(f"test_match must be one of {[int(m) for m in usable]}")
        val_match = usable[(usable.index(test_match) + 1) % len(usable)]
        out = {"train": scenes[(match != test_match) & (match != val_match)],
               "val": scenes[match == val_match], "test": scenes[match == test_match]}
    else:
        raise ValueError(f"unknown protocol {protocol}")
    return {k: torch.from_numpy(v).float() for k, v in out.items()}


def rotate_half_turn(scenes):
    """The benchmark's training augmentation: append every scene rotated by 180 degrees."""
    return torch.cat([scenes, -scenes])


def augment(scenes, how="full"):
    """Random copy of a batch. full: flips of x and y and a swap of the two teams; rotate: half turns only."""
    B, n, device = len(scenes), (scenes.shape[2] - 1) // 2, scenes.device
    if how == "none":
        return scenes
    if how == "rotate":
        return scenes * torch.where(torch.rand(B, 1, 1, 1, device=device) < 0.5, -1.0, 1.0)
    sign = torch.where(torch.rand(B, 1, 1, 2, device=device) < 0.5, -1.0, 1.0)
    swapped = torch.cat([scenes[:, :, :1], scenes[:, :, 1 + n:], scenes[:, :, 1:1 + n]], 2)
    swap = torch.rand(B, 1, 1, 1, device=device) < 0.5
    return torch.where(swap, swapped, scenes) * sign


def scene_errors(pred, gt):
    """pred [B, K, FUT, 23, 2], gt [B, FUT, 23, 2], metres -> per-scene errors, each [B].

    Same definitions as JointDiff's metrics.py: SADE / SFDE choose one future for the whole
    scene, ADE / FDE choose one per agent. The best future is chosen per metric.
    """
    dist = torch.linalg.vector_norm(pred - gt.unsqueeze(1), dim=-1)  # [B, K, T, N]
    ade, fde = dist.mean(2), dist[:, :, -1]                          # [B, K, N]
    out = {}
    for name, d in (("sade", ade.mean(-1)), ("sfde", fde.mean(-1))):
        out[f"{name}_min"], out[f"{name}_avg"] = d.min(1).values, d.mean(1)
    for name, d in (("ade", ade), ("fde", fde)):
        out[f"{name}_min"], out[f"{name}_avg"] = d.min(1).values.mean(-1), d.mean((1, 2))
    return out


@torch.no_grad()
def evaluate(sample, scenes, device="cpu", batch_size=64):
    """sample(past [B, 10, 23, 2]) -> futures [B, K, 30, 23, 2]. Returns mean metrics in metres."""
    parts = []
    for i in range(0, len(scenes), batch_size):
        b = scenes[i:i + batch_size].to(device)
        parts.append({k: v.cpu() for k, v in scene_errors(sample(b[:, :OBS]), b[:, OBS:]).items()})
    return {k: torch.cat([p[k] for p in parts]).mean().item() for k in parts[0]}


def kinematic(decay, frames=3):
    """One future that continues the mean velocity of the last `frames` steps, damped per frame."""
    def sample(past):
        v = (past[:, -1:] - past[:, -1 - frames:-frames]) / frames
        w = torch.cumsum(decay ** torch.arange(FUT, device=past.device, dtype=past.dtype), 0)
        return (past[:, -1:] + v * w.view(1, FUT, 1, 1)).unsqueeze(1)
    return sample


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="benchmark_data/bundesliga")
    ap.add_argument("--protocol", default="official", choices=["official", "match"])
    ap.add_argument("--test-match", type=int)
    args = ap.parse_args()
    splits = load_scenes(args.data, args.protocol, test_match=args.test_match)
    print({k: len(v) for k, v in splits.items()})
    # The damping factor is chosen on training scenes only
    decay = min(np.linspace(0.80, 1.0, 21), key=lambda d: evaluate(kinematic(d), splits["train"])["sade_min"])
    for name, d in (("stand_still", 0.0), ("constant_velocity", 1.0), (f"damped_velocity {decay:.2f}", float(decay))):
        sample = (lambda p: p[:, -1:].expand(-1, FUT, -1, -1).unsqueeze(1)) if name == "stand_still" else kinematic(d)
        r = evaluate(sample, splits["test"])
        print(f"{name:22s} SADE {r['sade_min']:.2f}  SFDE {r['sfde_min']:.2f}  (one future, so min = avg)")


if __name__ == "__main__":
    main()