"""Train and test our multi-future model on the Bundesliga benchmark.

    python -m benchmark.train_multifuture --data benchmark_data/bundesliga             # no roles
    python -m benchmark.train_multifuture --data benchmark_data/bundesliga --slots 11  # latent roles
    python -m benchmark.train_multifuture --data benchmark_data/bundesliga --slots 11 --roles per_future

The best of the K joint futures receives the loss (scene-level winner takes all), plus a small
share for the mean over futures, which keeps the unused ones plausible. The checkpoint is
chosen on validation scenes; the test set is evaluated once, at the end.
"""
import argparse
import copy
import json
import math
import os
import time

import torch

from benchmark.bundes import OBS, K, evaluate, load_scenes
from models.MultiFuture import MultiFuture


def augment(scenes):
    """Per scene: random flips of x and y, and a random swap of the two teams."""
    B, n = len(scenes), (scenes.shape[2] - 1) // 2
    sign = torch.where(torch.rand(B, 1, 1, 2, device=scenes.device) < 0.5, -1.0, 1.0)
    swapped = torch.cat([scenes[:, :, :1], scenes[:, :, 1 + n:], scenes[:, :, 1:1 + n]], 2)
    swap = torch.rand(B, 1, 1, 1, device=scenes.device) < 0.5
    return torch.where(swap, swapped, scenes) * sign


def joint_loss(pred, gt, avg_weight):
    """pred [B, K, T, N, 2], gt [B, T, N, 2], metres."""
    sade = torch.linalg.vector_norm(pred - gt.unsqueeze(1), dim=-1).mean((2, 3))  # [B, K]
    return (sade.min(1).values + avg_weight * sade.mean(1)).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="benchmark_data/bundesliga")
    ap.add_argument("--out", default="runs/multifuture")
    ap.add_argument("--protocol", default="official", choices=["official", "match"])
    ap.add_argument("--test-match", type=int)
    ap.add_argument("--slots", type=int, default=1, help="latent roles; 1 = none")
    ap.add_argument("--roles", default="shared", choices=["shared", "per_future"],
                    help="one role assignment per scene, or a new one in every future")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--avg-weight", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-scenes", type=int, help="smoke test: use only this many scenes per split")
    args = ap.parse_args()

    splits = load_scenes(args.data, args.protocol, test_match=args.test_match)  # same split for every seed
    if args.max_scenes:
        splits = {k: v[:args.max_scenes] for k, v in splits.items()}
    torch.manual_seed(args.seed)
    train = splits["train"].to(args.device)
    model = MultiFuture(modes=K, dim=args.dim, num_slots=args.slots, roles=args.roles, dropout=args.dropout).to(args.device)
    averaged = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(train) / args.batch_size)
    total_steps, warmup = steps * args.epochs, max(1, steps * args.epochs // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * (
        0.01 + 0.99 * (1 + math.cos(math.pi * min(1.0, s / total_steps))) / 2))
    os.makedirs(args.out, exist_ok=True)
    print(f"scenes {({k: len(v) for k, v in splits.items()})} steps/epoch {steps} slots {args.slots} "
          f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best, start = None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(train), device=args.device).split(args.batch_size):
            scenes = augment(train[idx])
            loss = joint_loss(model(scenes[:, :OBS]), scenes[:, OBS:], args.avg_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for a, p in zip(averaged.parameters(), model.parameters()):
                    a.lerp_(p, 1 - args.ema)
                for a, b in zip(averaged.buffers(), model.buffers()):
                    a.copy_(b)  # batch norm statistics are already running averages
            total += loss.item()
        if epoch % args.eval_every and epoch != args.epochs:
            continue
        r = evaluate(averaged, splits["val"], args.device)
        if not math.isfinite(r["sade_min"]):
            raise RuntimeError(f"validation error is not finite at epoch {epoch}")
        mark = ""
        if best is None or r["sade_min"] < best["val"]["sade_min"]:
            best = {"epoch": epoch, "val": r, "args": vars(args),
                    "model": {k: v.cpu().clone() for k, v in averaged.state_dict().items()}}
            torch.save(best, os.path.join(args.out, "best.pt"))
            mark = " *"
        print(f"epoch {epoch:4d} loss {total / steps:.3f} val SADE {r['sade_min']:.2f}/{r['sade_avg']:.2f} "
              f"SFDE {r['sfde_min']:.2f}/{r['sfde_avg']:.2f} ADE {r['ade_min']:.2f} FDE {r['fde_min']:.2f} "
              f"{time.time() - start:.0f}s{mark}", flush=True)

    averaged.load_state_dict(best["model"])
    result = {"model": f"MultiFuture_s{args.slots}" + ("_per_future" if args.roles == "per_future" else ""), "args": vars(args), "epoch": best["epoch"], "val": best["val"],
              "test": evaluate(averaged, splits["test"], args.device), "seconds": round(time.time() - start)}
    with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print("test", {k: round(v, 3) for k, v in result["test"].items()})


if __name__ == "__main__":
    main()
