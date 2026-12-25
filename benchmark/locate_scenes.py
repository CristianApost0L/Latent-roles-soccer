"""Find the match and time of every benchmark scene, which the benchmark does not publish.

    python -m benchmark.locate_scenes --raw raw_data --data benchmark_data/bundesliga

Writes scene_index.npz: {train,test}_match (position in DFL_IDS), _frame (10 Hz), _dist (metres).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from scripts.preprocess import DFL_IDS, load_dfl

MAX_DIST = 0.3  # m; a wrong match is about 2.4 m away


def features(players):
    """Sorted x and sorted y: independent of player order, and small moves stay small."""
    return np.concatenate([np.sort(players[..., 0], -1), np.sort(players[..., 1], -1)], -1)


def nearest(raw, mid, first_frames):
    """Closest 22-player frame of one match, trying both pitch orientations."""
    pos = load_dfl(raw, mid)[0]
    seen = ~np.isnan(pos).any(-1)
    frames = np.flatnonzero(seen.sum(1) == 22)
    tree = cKDTree(features(pos[frames][seen[frames]].reshape(-1, 22, 2)))
    dist, frame = np.full(len(first_frames), np.inf), np.zeros(len(first_frames), int)
    for sign in (1, -1):
        d, i = tree.query(features(sign * first_frames))
        d, better = d / np.sqrt(44), d / np.sqrt(44) < dist
        dist[better], frame[better] = d[better], frames[i[better]]
    return dist, frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="raw_data")
    ap.add_argument("--data", default="benchmark_data/bundesliga")
    args = ap.parse_args()
    parts = {s: np.load(os.path.join(args.data, f"{s}.npy"), allow_pickle=False)[:, 0, 1:] for s in ("train", "test")}
    first = np.concatenate(list(parts.values()))
    with ProcessPoolExecutor(len(DFL_IDS)) as pool:
        found = list(pool.map(nearest, [args.raw] * len(DFL_IDS), DFL_IDS, [first] * len(DFL_IDS)))
    dist, frame = (np.stack(a) for a in zip(*found))
    match, rows = dist.argmin(0), np.arange(len(first))
    dist, frame = dist[match, rows], frame[match, rows]
    if dist.max() > MAX_DIST:
        raise RuntimeError(f"{(dist > MAX_DIST).sum()} scenes not found in the raw matches")

    n = len(parts["train"])
    np.savez(os.path.join(args.data, "scene_index.npz"), train_match=match[:n], test_match=match[n:],
             train_frame=frame[:n], test_frame=frame[n:], train_dist=dist[:n], test_dist=dist[n:])
    gap = np.array([np.abs(frame[:n][match[:n] == m] - t).min() for m, t in zip(match[n:], frame[n:])]) / 10
    print(f"scenes per match: train {np.bincount(match[:n], minlength=7)}, test {np.bincount(match[n:], minlength=7)}")
    print(f"test scenes: {(gap < 6.3).mean():.1%} overlap a train scene, {(gap < 6.6).mean():.1%} are adjacent to one")


if __name__ == "__main__":
    main()