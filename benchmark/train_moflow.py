"""Train and test MoFlow (CVPR 2025) on the Bundesliga benchmark.

    git clone https://github.com/DSL-Lab/MoFlow && git -C MoFlow checkout f1b89b0
    git -C MoFlow apply /path/to/benchmark/moflow_agents.patch
    python -m benchmark.train_moflow --moflow MoFlow --data benchmark_data/bundesliga

Network, flow matching loss and sampler are the authors' code; the settings are those of their
NBA recipe (README: --tied_noise --fm_in_scaling, lr 1e-3, batch 192). Differences:
- the loop is ours: theirs hard-codes 4 x 5 frames, takes the minimum of the joint metrics
  over a whole batch instead of per scene, and selects the checkpoint on the test set;
- agents, horizon and sigma_data follow this dataset.
"""
import argparse
import json
import logging
import math
import os
import sys
import time

import torch
import yaml
from easydict import EasyDict

from benchmark.bundes import AGENTS, FUT, K, OBS, augment, evaluate, load_scenes, rotate_half_turn

# MoFlow expects team 1, team 2, ball; the benchmark stores the ball first
TO_MOFLOW = list(range(1, AGENTS)) + [0]
FROM_MOFLOW = [AGENTS - 1] + list(range(AGENTS - 1))


def build_config(repo, device, loss_mode, epochs, lr):
    with open(os.path.join(repo, "cfg", "nba", "cor_fm.yml"), encoding="utf-8") as f:
        cfg = EasyDict(yaml.safe_load(f))
    cfg.update(past_frames=OBS, future_frames=FUT, agents=AGENTS, device=device, data_norm="min_max",
               logit_norm_mean=-0.5, logit_norm_std=1.5, fm_wrapper="direct", fm_rew_sqrt=False,
               fm_in_scaling=True, tied_noise=True, drop_method="emb", drop_logi_k=20.0, drop_logi_m=0.5,
               LOSS_NN_MODE=loss_mode, LOSS_REG_REDUCTION="sum", LOSS_REG_SQUARED=False, LOSS_VELOCITY=False)
    if loss_mode == "both":
        cfg.OPTIMIZATION.LOSS_WEIGHTS.omega = 1.0  # 0 in the NBA file: the scene term would vanish
    cfg.MODEL.USE_PRE_NORM = False
    cfg.MODEL.MODEL_OUT_DIM = 2 * FUT
    cfg.MODEL.REGRESSION_MLPS[-1] = 2 * FUT
    cfg.MODEL.CONTEXT_ENCODER.NUM_OF_ATTN_NEIGHBORS = AGENTS
    cfg.OPTIMIZATION.NUM_EPOCHS, cfg.OPTIMIZATION.LR = epochs, lr
    assert cfg.denoising_head_preds == cfg.MODEL.NUM_PROPOSED_QUERY == K
    return cfg


def past_features(past):
    """[B, 10, 23, 2] metres -> [B, 23, 10, 6]: absolute, relative and velocity, as in dataloader_nba.py."""
    p = past[:, :, TO_MOFLOW].transpose(1, 2)
    rel = p - p[:, :, -1:]
    vel = torch.cat([rel[:, :, 1:] - rel[:, :, :-1], torch.zeros_like(rel[:, :, -1:])], 2)
    return torch.cat([p, rel, vel], -1)


def future_displacement(scenes):
    """[B, 40, 23, 2] -> [B, 23, 30, 2] metres from the last observed position."""
    s = scenes[:, :, TO_MOFLOW].transpose(1, 2)
    return s[:, :, OBS:] - s[:, :, OBS - 1:OBS]


def make_sampler(denoiser, cfg):
    def sample(past):
        data = {"past_traj_original_scale": past_features(past), "batch_size": len(past),
                "fut_traj": past.new_zeros(len(past), AGENTS, FUT, 2)}  # only read for logging
        y = denoiser.sample(data, num_trajs=K)[0].reshape(len(past), K, AGENTS, FUT, 2)
        y = (y + 1) / 2 * (cfg.fut_traj_max - cfg.fut_traj_min) + cfg.fut_traj_min
        return past[:, None, -1:] + y.transpose(2, 3)[:, :, :, FROM_MOFLOW]
    return sample


def lr_factor(step, total, lr, floor):
    """Linear warmup over 5% of the steps, then cosine: MoFlow's cosineAnnealingLRwithWarmup."""
    warmup = max(1, int(total * 0.05))
    if step < warmup:
        return max(floor / lr, step / warmup)
    p = (step - warmup) / max(1, total - warmup)
    return floor / lr + (1 - floor / lr) * (1 + math.cos(math.pi * p)) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moflow", required=True, help="patched MoFlow checkout")
    ap.add_argument("--data", default="benchmark_data/bundesliga")
    ap.add_argument("--out", default="runs/moflow")
    ap.add_argument("--protocol", default="official", choices=["official", "match"])
    ap.add_argument("--test-match", type=int)
    ap.add_argument("--loss-mode", default="agent", choices=["agent", "scene", "both"],
                    help="which future receives the loss: the best per agent (NBA recipe) or per scene")
    ap.add_argument("--augment", default="rotate", choices=["rotate", "full"],
                    help="rotate: the benchmark's half turn; full: the flips and team swaps of our model")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-scenes", type=int, help="smoke test: use only this many scenes per split")
    args = ap.parse_args()

    # MoFlow's `models` has no __init__.py, so this project's package would win wherever it is on the path
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:] = [os.path.abspath(args.moflow)] + [p for p in sys.path if os.path.abspath(p) != root]
    from models.backbone import MotionTransformer
    from models.flow_matching import FlowMatcher

    torch.manual_seed(args.seed)
    logger = logging.getLogger("moflow")
    logger.setLevel(logging.WARNING)  # the sampler logs every step
    cfg = build_config(args.moflow, args.device, args.loss_mode, args.epochs, args.lr)
    splits = load_scenes(args.data, args.protocol, seed=args.seed, test_match=args.test_match)
    if args.max_scenes:
        splits = {k: v[:args.max_scenes] for k, v in splits.items()}
    train = rotate_half_turn(splits["train"]).to(args.device)
    fut = future_displacement(train)
    cfg.fut_traj_min, cfg.fut_traj_max = fut.min().item(), fut.max().item()
    fut = (fut - cfg.fut_traj_min) / (cfg.fut_traj_max - cfg.fut_traj_min) * 2 - 1
    cfg.sigma_data = fut.std().item()  # input scaling assumes this is the std of the normalised target
    past = past_features(train[:, :OBS])

    denoiser = FlowMatcher(cfg, MotionTransformer(cfg.MODEL, logger, cfg), logger).to(args.device)
    opt = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=cfg.OPTIMIZATION.WEIGHT_DECAY)
    steps = math.ceil(len(train) / args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, steps * args.epochs, args.lr, cfg.OPTIMIZATION.LR_CLIP))
    sample = make_sampler(denoiser, cfg)
    metric = "ade_min" if args.loss_mode == "agent" else "sade_min"
    os.makedirs(args.out, exist_ok=True)
    print(f"scenes {({k: len(v) for k, v in splits.items()})} steps/epoch {steps} sigma_data {cfg.sigma_data:.3f} "
          f"target range [{cfg.fut_traj_min:.1f}, {cfg.fut_traj_max:.1f}] m "
          f"parameters {sum(p.numel() for p in denoiser.parameters()):,}", flush=True)

    best, start = None, time.time()
    for epoch in range(1, args.epochs + 1):
        denoiser.train()
        total = 0.0
        for idx in torch.randperm(len(train), device=args.device).split(args.batch_size):
            p, y = past[idx], fut[idx]
            if args.augment == "full":
                scenes = augment(train[idx])
                p = past_features(scenes[:, :OBS])
                y = future_displacement(scenes)
                y = (y - cfg.fut_traj_min) / (cfg.fut_traj_max - cfg.fut_traj_min) * 2 - 1
            data = {"past_traj_original_scale": p, "fut_traj": y, "batch_size": len(idx)}
            loss = denoiser(data, {"cur_epoch": epoch - 1})[0]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % args.eval_every and epoch != args.epochs:
            continue
        denoiser.eval()
        r = evaluate(sample, splits["val"], args.device)
        if not math.isfinite(r[metric]):
            raise RuntimeError(f"validation {metric} is not finite at epoch {epoch}")
        mark = ""
        if best is None or r[metric] < best["val"][metric]:
            best = {"epoch": epoch, "val": r, "model": {k: v.cpu().clone() for k, v in denoiser.state_dict().items()}}
            torch.save(best, os.path.join(args.out, "best.pt"))
            mark = " *"
        print(f"epoch {epoch:4d} loss {total / steps:.2f} val SADE {r['sade_min']:.2f}/{r['sade_avg']:.2f} "
              f"SFDE {r['sfde_min']:.2f}/{r['sfde_avg']:.2f} ADE {r['ade_min']:.2f} FDE {r['fde_min']:.2f} "
              f"{time.time() - start:.0f}s{mark}", flush=True)

    denoiser.load_state_dict(best["model"])
    denoiser.eval()
    result = {"model": "MoFlow", "args": vars(args), "epoch": best["epoch"], "val": best["val"],
              "test": evaluate(sample, splits["test"], args.device), "seconds": round(time.time() - start)}
    with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print("test", {k: round(v, 3) for k, v in result["test"].items()})


if __name__ == "__main__":
    main()