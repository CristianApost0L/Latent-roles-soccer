"""
Build forecasting windows from raw SkillCorner / Metrica tracking data.

    python scripts/preprocess.py --raw raw_data --out preprocessed_data_v2

Expected layout (see README): raw/skillcorner/{id}_match.json,
raw/skillcorner/{id}_tracking_extrapolated.jsonl, raw/metrica/Sample_Game_*.csv

Positions are stored divided by PITCH_L on BOTH axes, so one unit is 105 m
along x and along y.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

SKILLCORNER_IDS = ["2017461", "2015213", "2013725", "2011166", "2006229",
                   "1996435", "1953632", "1925299", "1899585", "1886347"]

L, W, FREQ = CONF["PITCH_L"], CONF["PITCH_W"], CONF["FREQ"]
T_IN, T_OUT, STEP = CONF["IN_WIN"], CONF["OUT_WIN"], CONF["OUT_STEP"]
MAX_GAP = 5             # frames: longest hole filled by interpolation
MAX_SPEED_PLAYER = 15.0  # m/s
MAX_SPEED_BALL = 60.0    # m/s
MIN_AVG_SPEED = 1.3      # m/s over the observed window (drops static scenes)
PITCH_MARGIN = 5.0       # m outside the lines still accepted


def fill_short_gaps(track, max_gap=MAX_GAP):
    """Interpolate NaN runs of at most max_gap frames, bounded on both sides.

    Longer runs are left untouched (pandas' `limit` would fill their borders
    with values interpolated across the whole hole).
    """
    bad = np.isnan(track).any(axis=1)
    if not bad.any() or bad.all():
        return track
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(np.int8), 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        if start == 0 or end == len(track) or end - start > max_gap:
            continue
        a = np.arange(1, end - start + 1)[:, None] / (end - start + 1)
        track[start:end] = track[start - 1] * (1 - a) + track[end] * a
    return track


def load_skillcorner(raw, mid):
    """Return pos [T, P, 2] in metres, detected [T, P], team [P], ball [T, 2], period [T]."""
    base = os.path.join(raw, "skillcorner", mid)
    with open(f"{base}_match.json", encoding="utf-8") as f:
        meta = json.load(f)
    home = meta["home_team"]["id"]
    # Every squad member gets a column, so substitutes are tracked too.
    # Goalkeepers first, then metadata order: stable within a match.
    squad = sorted(meta["players"], key=lambda p: p["player_role"]["acronym"] != "GK")
    col = {p["id"]: i for i, p in enumerate(squad)}
    team = np.array([0 if p["team_id"] == home else 1 for p in squad])

    with open(f"{base}_tracking_extrapolated.jsonl", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    T = len(lines)
    pos = np.full((T, len(squad), 2), np.nan, np.float32)
    det = np.zeros((T, len(squad)), bool)
    ball = np.full((T, 2), np.nan, np.float32)
    period = np.zeros(T, np.int64)
    for t, line in enumerate(lines):  # parse one frame at a time: the full match needs > 1 GB
        fr = json.loads(line)
        period[t] = fr.get("period") or 0
        b = fr.get("ball_data") or {}
        if b.get("x") is not None and b.get("y") is not None:
            ball[t] = b["x"], b["y"]
        for p in fr.get("player_data") or []:
            c = col.get(p.get("player_id"))
            if c is not None and p.get("x") is not None and p.get("y") is not None:
                pos[t, c] = p["x"], p["y"]
                det[t, c] = bool(p.get("is_detected"))
    scale = np.array([L / meta["pitch_length"], W / meta["pitch_width"]], np.float32)
    return pos * scale, det, team, ball * scale, period


def load_metrica(raw, game):
    """Same outputs as load_skillcorner. All Metrica players are detected."""
    def read(side):
        path = os.path.join(raw, "metrica", f"Sample_Game_{game}_RawTrackingData_{side}_Team.csv")
        return pd.read_csv(path, skiprows=3, header=None).apply(
            pd.to_numeric, errors="coerce").to_numpy(np.float64)

    home, away = read("Home"), read("Away")
    n = min(len(home), len(away))
    # Columns: period, frame, time, (x, y) per player; home and away files both end with the ball.
    data = np.concatenate([home[:n, 3:-2], away[:n, 3:-2], home[:n, -2:]], axis=1)
    n_home = (home.shape[1] - 5) // 2
    n_away = (away.shape[1] - 5) // 2
    out, periods = [], []
    for per in np.unique(home[:n, 0]):
        rows = home[:n, 0] == per
        t = home[:n, 2][rows]
        # Sample at exact 0.1 s instants: averaging 100 ms bins of a 25 Hz signal
        # alternates between 2 and 3 samples and makes velocities oscillate.
        grid = np.arange(t[0], t[-1], 1.0 / FREQ)
        hi = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        a = ((grid - t[hi - 1]) / (t[hi] - t[hi - 1]))[:, None]
        d = data[rows]
        out.append(d[hi - 1] * (1 - a) + d[hi] * a)
        periods.append(np.full(len(grid), int(per)))
    xy = np.concatenate(out).reshape(-1, n_home + n_away + 1, 2)
    xy = (xy - 0.5) * np.array([L, -W])
    pos, ball = xy[:, :-1].astype(np.float32), xy[:, -1].astype(np.float32)
    team = np.r_[np.zeros(n_home, int), np.ones(n_away, int)]
    return pos, ~np.isnan(pos).any(-1), team, ball, np.concatenate(periods)


def build_windows(pos, det, team, ball, period):
    """Cut valid windows. Every check covers the 6 s target as well as the input."""
    for per in np.unique(period[period > 0]):
        rows = np.flatnonzero(period == per)
        a, b = rows[0], rows[-1] + 1
        for c in range(pos.shape[1]):
            pos[a:b, c] = fill_short_gaps(pos[a:b, c])
        ball[a:b] = fill_short_gaps(ball[a:b])

    limit = np.array([L / 2, W / 2]) + PITCH_MARGIN
    out_idx = np.arange(STEP, T_OUT + 1, STEP) - 1
    total = T_IN + T_OUT
    drop = Counter()
    keep = {k: [] for k in ("players", "ball", "target_players", "target_ball",
                            "detected", "target_detected", "start_frame")}
    for i in range(0, len(pos) - total + 1, FREQ):
        per = period[i:i + total]
        if per[0] == 0 or (per != per[0]).any():
            drop["period"] += 1
            continue
        p = pos[i:i + total]
        # Players are chosen per window: a substitute simply appears in later windows.
        present = ~np.isnan(p).any(axis=(0, 2))
        ids = np.flatnonzero(present)
        ids = np.r_[ids[team[ids] == 0], ids[team[ids] == 1]]
        if (team[ids] == 0).sum() != 11 or (team[ids] == 1).sum() != 11:
            drop["not_11v11"] += 1
            continue
        b = ball[i:i + total]
        if np.isnan(b[:T_IN]).any():
            drop["ball_missing"] += 1
            continue
        p = p[:, ids]
        if (np.abs(p) > limit).any():
            drop["off_pitch"] += 1
            continue
        speed = np.linalg.norm(np.diff(p, axis=0), axis=-1) * FREQ
        ball_speed = np.linalg.norm(np.diff(b[:T_IN], axis=0), axis=-1) * FREQ
        if speed.max() > MAX_SPEED_PLAYER or ball_speed.max() > MAX_SPEED_BALL:
            drop["speed"] += 1
            continue
        if speed[:T_IN - 1].mean() < MIN_AVG_SPEED:
            drop["static"] += 1
            continue
        d = det[i:i + total][:, ids]
        keep["players"].append(p[:T_IN] / L)
        keep["target_players"].append(p[T_IN:][out_idx] / L)
        keep["ball"].append(b[:T_IN] / L)
        keep["target_ball"].append(b[T_IN:][out_idx] / L)
        keep["detected"].append(d[:T_IN])
        keep["target_detected"].append(d[T_IN:][out_idx])
        keep["start_frame"].append(i)
        drop["kept"] += 1
    return keep, drop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="raw_data")
    ap.add_argument("--out", default="preprocessed_data_v2")
    ap.add_argument("--only", help="process one recording, e.g. match_0 or game_1")
    args = ap.parse_args()

    jobs = [("skillcorner", f"match_{i}", mid) for i, mid in enumerate(SKILLCORNER_IDS)]
    jobs += [("metrica", f"game_{i}", i + 1) for i in range(2)]
    for source, name, key in jobs:
        if args.only and args.only != name:
            continue
        load = load_skillcorner if source == "skillcorner" else load_metrica
        pos, det, team, ball, period = load(args.raw, key)
        keep, drop = build_windows(pos, det, team, ball, period)
        data = {k: torch.from_numpy(np.asarray(v)) for k, v in keep.items()}
        data["n_sequences"] = drop["kept"]
        data["second_half_from"] = int(np.flatnonzero(period == 2)[0])
        os.makedirs(os.path.join(args.out, source), exist_ok=True)
        torch.save(data, os.path.join(args.out, source, f"{name}.pt"))
        late = (data["start_frame"] >= data["second_half_from"]).float().mean()
        print(f"{name}: {dict(drop)} | second half {late:.0%} | "
              f"target detected {data['target_detected'].float().mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
