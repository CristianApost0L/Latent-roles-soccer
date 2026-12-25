"""Train and test CausalTraj (AI4TS workshop, AAAI 2026) on the Bundesliga benchmark.

    git clone https://github.com/causaltraj/causal-traj && git -C causal-traj checkout 925750f
    python -m benchmark.train_causaltraj --causaltraj causal-traj --data benchmark_data/bundesliga

Network, likelihood and sampling step are the authors' code, which states no license and is
therefore not copied here. Network and optimiser settings come from their football config.
Differences:
- the loop is ours: theirs needs Lightning and wandb, and selects the checkpoint on the test set;
- position scaling follows this pitch (metres, origin at the centre), again to about [-2, 2];
- the K futures are rolled out as one batch instead of one after the other;
- matrix products use TF32, which nearly halves the step time on an A100. Training needs about 36 GB.
"""
import argparse
import json
import math
import os
import sys
import time
import types

import torch
import yaml

from benchmark.bundes import AGENTS, FUT, OBS, K, evaluate, load_scenes, rotate_half_turn

# CausalTraj expects team 1, team 2, ball; the benchmark stores the ball first
TO_CAUSAL = list(range(1, AGENTS)) + [0]
FROM_CAUSAL = [AGENTS - 1] + list(range(AGENTS - 1))
POS_STD = (26.25, 17.0)  # metres: half of the half pitch


def import_causaltraj(repo):
    """Their package is called `src`, like ours: take this project off the path first."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:] = [os.path.abspath(repo)] + [p for p in sys.path if os.path.abspath(p) != root]
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:  # only the Mamba variant needs it; the football config does not use it
        stub = types.ModuleType("src.modules.mamba2mixer_encoder")
        stub.Mamba2MixerEncoder = None
        sys.modules[stub.__name__] = stub
    from src.models import CausalTrajModel
    from src.utils import prob
    return CausalTrajModel, prob


def step_features(pos, prev, diff_std):
    """Scaled position and scaled displacement since the previous frame."""
    return torch.cat([pos / pos.new_tensor(POS_STD), (pos - prev) / diff_std], -1)


def sequence_features(pos, diff_std):
    """[B, T, 23, 2] metres, ball last -> [B, T, 23, 4]; the first displacement is zero."""
    return step_features(pos, torch.cat([pos[:, :1], pos[:, :-1]], 1), diff_std)


def make_sampler(model, prob, diff_std, min_std):
    def draw(reg, cls, cov):
        """One joint displacement [B, 1, 23, 2] in metres from the mixture of the last frame."""
        return prob.sample_mog_block2d(reg[:, -1], cls[:, -1], cov[:, -1], S=1, eps=min_std)[0] * diff_std

    def sample(past):
        B, pos = len(past), past[:, :, TO_CAUSAL]
        *out, cache = model(sequence_features(pos, diff_std), return_cache=True)
        out = [o[:, -1:].repeat_interleave(K, 0) for o in out]
        inner = cache["past_encoder_cache"]  # tensors [B * 23, D, T]
        for name, t in inner.items():
            inner[name] = t.unflatten(0, (B, AGENTS)).repeat_interleave(K, 0).flatten(0, 1)
        prev, frames = pos[:, -1:].repeat_interleave(K, 0), []
        for t in range(FUT):
            cur = prev + draw(*out)
            frames.append(cur)
            if t < FUT - 1:
                out = model.generate(step_features(cur, prev, diff_std), cache)
            prev = cur
        return torch.cat(frames, 1)[:, :, FROM_CAUSAL].unflatten(0, (B, K))
    return sample


def nll_loss(model, prob, scenes, diff_std, min_std, entropy_weight):
    """Next-frame likelihood over the whole scene, minus their bonus for using all components."""
    pos = scenes[:, :, TO_CAUSAL]
    target = (pos[:, 1:] - pos[:, :-1]) / diff_std
    reg, cls, cov, _ = model(sequence_features(pos, diff_std)[:, :-1])
    nll = prob.nll_mog_block2d(y=target.flatten(0, 1), mu=reg.flatten(0, 1), log_pi=cls.flatten(0, 1),
                               L_packed=cov.flatten(0, 1), eps=min_std)
    return nll - entropy_weight * prob.categorical_entropy(cls)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--causaltraj", required=True, help="CausalTraj checkout")
    ap.add_argument("--data", default="benchmark_data/bundesliga")
    ap.add_argument("--out", default="runs/causaltraj")
    ap.add_argument("--protocol", default="official", choices=["official", "match"])
    ap.add_argument("--test-match", type=int)
    ap.add_argument("--epochs", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=32, help="scenes; memory grows with 20 futures each")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-scenes", type=int, help="smoke test: use only this many scenes per split")
    args = ap.parse_args()

    with open(os.path.join(args.causaltraj, "configs", "footballu", "cpointnet_default.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    CausalTrajModel, prob = import_causaltraj(args.causaltraj)
    ui, uo = cfg["interface"], cfg["optimizer"]
    diff_std, min_std = ui["diff_std"][0], ui["min_std"]
    assert cfg["model"]["args"]["num_agents"] == AGENTS

    splits = load_scenes(args.data, args.protocol, test_match=args.test_match)  # same split for every seed
    if args.max_scenes:
        splits = {k: v[:args.max_scenes] for k, v in splits.items()}
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    train = rotate_half_turn(splits["train"]).to(args.device)
    model = CausalTrajModel(**cfg["model"]["args"]).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=uo["lr"], weight_decay=uo["weight_decay"], betas=(0.9, 0.95))
    steps = math.ceil(len(train) / args.batch_size)
    s = uo["lr_schedule"]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=uo["lr"], total_steps=steps * args.epochs, pct_start=s["pct_start"], cycle_momentum=False,
        div_factor=s["div_factor"], final_div_factor=s["final_div_factor"])
    sample = make_sampler(model, prob, diff_std, min_std)
    os.makedirs(args.out, exist_ok=True)
    print(f"scenes {({k: len(v) for k, v in splits.items()})} steps/epoch {steps} "
          f"parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)

    best, start = None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(train), device=args.device).split(args.batch_size):
            loss = nll_loss(model, prob, train[idx], diff_std, min_std, ui["entropy_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["trainer"]["gradient_clip_val"])
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % args.eval_every and epoch != args.epochs:
            continue
        model.eval()
        r = evaluate(sample, splits["val"], args.device, args.eval_batch_size)
        if not math.isfinite(r["sade_min"]):
            raise RuntimeError(f"validation error is not finite at epoch {epoch}")
        mark = ""
        if best is None or r["sade_min"] < best["val"]["sade_min"]:
            best = {"epoch": epoch, "val": r, "model": {k: v.cpu().clone() for k, v in model.state_dict().items()}}
            torch.save(best, os.path.join(args.out, "best.pt"))
            mark = " *"
        print(f"epoch {epoch:4d} loss {total / steps:.2f} val SADE {r['sade_min']:.2f}/{r['sade_avg']:.2f} "
              f"SFDE {r['sfde_min']:.2f}/{r['sfde_avg']:.2f} ADE {r['ade_min']:.2f} FDE {r['fde_min']:.2f} "
              f"{time.time() - start:.0f}s{mark}", flush=True)

    model.load_state_dict(best["model"])
    model.eval()
    result = {"model": "CausalTraj", "args": vars(args), "epoch": best["epoch"], "val": best["val"],
              "test": evaluate(sample, splits["test"], args.device, args.eval_batch_size),
              "seconds": round(time.time() - start)}
    with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print("test", {k: round(v, 3) for k, v in result["test"].items()})


if __name__ == "__main__":
    main()
