import glob
import math
import os
import random
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.augmentations import augment_batch
from src.constants import CONF

KEYS = ("players", "ball", "target_players", "target_detected")

# Preprocessing divides x AND y by PITCH_L, so this is the scale of both axes.
# Using (105, 68) here shrinks every lateral error by 35%.
SCALE_M = CONF["PITCH_L"]


def make_folds(groups, n_folds, seed):
    """Deal the matches of every source over the folds, so each fold mixes sources."""
    folds, k = [[] for _ in range(n_folds)], 0
    for files in groups:
        files = list(files)
        random.Random(seed).shuffle(files)
        for f in files:
            folds[k % n_folds].append(f)
            k += 1
    return folds


def load_splits(data_dir, seed=42, sources=("skillcorner", "metrica", "dfl"), fold=None, n_folds=5):
    """Split by match.

    fold=None: one 80/10/10 split; without "dfl" it is the split of the original notebooks.
    fold=k: cross-validation. Fold k is the test set, fold k+1 selects the epoch, the rest trains.
    """
    by_source = [sorted(glob.glob(os.path.join(data_dir, s, "*.pt"))) for s in sources]
    files = [f for group in by_source for f in group]
    if len(files) < 3:
        raise FileNotFoundError(f"Expected at least 3 matches in {data_dir}, found {len(files)}")
    if fold is not None:
        folds = make_folds(by_source, n_folds, seed)
        test, val = folds[fold], folds[(fold + 1) % n_folds]
        groups = {"train": [f for f in files if f not in test + val], "val": val, "test": test}
        return _load_groups(groups)
    random.Random(seed).shuffle(files)
    n_train, n_val = int(len(files) * CONF["TRAIN_SIZE"]), int(len(files) * CONF["VALIDATION_SIZE"])
    groups = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}
    return _load_groups(groups)


def _load_groups(groups):
    splits = {}
    for name, paths in groups.items():
        matches = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
        splits[name] = {k: torch.cat([m[k] for m in matches]) for k in KEYS}
        splits[name]["files"] = [os.path.basename(p) for p in paths]
        splits[name]["sizes"] = [len(m["players"]) for m in matches]
        for k in ("players", "ball", "target_players"):
            if not torch.isfinite(splits[name][k]).all():
                raise ValueError(f"{name}/{k} has missing values: rebuild the data with scripts/preprocess.py")
    return splits


def batches(split, batch_size, device, generator=None):
    n = len(split["players"])
    order = torch.arange(n) if generator is None else torch.randperm(n, generator=generator)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield tuple(split[k][idx].to(device, non_blocking=True) for k in ("players", "ball", "target_players"))


@torch.no_grad()
def evaluate_detected(predict, split, device, batch_size=256):
    """ADE / FDE in metres over the waypoints the camera really saw.

    SkillCorner extrapolates off-screen players (31-47% of the targets, by match), so the
    plain metrics partly measure agreement with the provider's own motion model.
    """
    seen, err = torch.zeros(2), torch.zeros(2)
    for i, (x, ball, y) in enumerate(batches(split, batch_size, device)):
        mask = split["target_detected"][i * batch_size:(i + 1) * batch_size].to(device)
        dist = torch.norm((predict(x, ball) - y) * SCALE_M, dim=-1) * mask
        err += torch.stack([dist.sum(), dist[:, -1].sum()]).cpu()
        seen += torch.stack([mask.sum(), mask[:, -1].sum()]).cpu()
    return tuple((err / seen).tolist())


@torch.no_grad()
def evaluate(predict, split, device, batch_size=256):
    """Scene-level jADE / jFDE in metres, averaged over scenes."""
    ade = fde = 0.0
    for x, ball, y in batches(split, batch_size, device):
        dist = torch.norm((predict(x, ball) - y) * SCALE_M, dim=-1)  # [B, P, N]
        ade += dist.mean(dim=(1, 2)).sum().item()
        fde += dist[:, -1].mean(dim=1).sum().item()
    n = len(split["players"])
    return ade / n, fde / n


def evaluate_by_match(predict, split, device):
    """{match: [windows, jADE, jFDE]}: matches, not overlapping windows, are the independent samples."""
    out, start = {}, 0
    for name, n in zip(split["files"], split["sizes"]):
        part = {k: split[k][start:start + n] for k in KEYS}
        out[name] = [n, *evaluate(predict, part, device)]
        start += n
    return out


def kinematic_baselines():
    """Predictors without parameters. A trained model that cannot beat them learned nothing useful."""
    P, step = CONF["pred_len"], CONF["OUT_STEP"]

    def moving(x, decay):
        v = (x[:, -1:] - x[:, -6:-5]) / 5 * step  # displacement per waypoint, from the last 0.5 s
        k = torch.cumsum(decay ** torch.arange(P, device=x.device, dtype=x.dtype), 0)
        return x[:, -1:] + v * k.view(1, P, 1, 1)

    return {
        "stand_still": lambda x, b: x[:, -1:].expand(-1, P, -1, -1),
        "constant_velocity": lambda x, b: moving(x, 1.0),
        "damped_velocity": lambda x, b: moving(x, 0.75),
    }


@torch.no_grad()
def slot_diagnostics(model, split, device, temperature, max_scenes=512):
    """Numbers that reveal slot collapse.

    entropy: H(slot | player) / log S, 1 = every player spread over all slots
    slots_used: exp of the entropy of slot usage inside a scene, 1 = one slot takes everybody
    motion_spread: std of predicted final displacement across players / ground truth,
                   near 0 = all players receive the same motion
    """
    sub = {k: split[k][:max_scenes] for k in ("players", "ball", "target_players")}
    H = pred_std = true_std = 0.0
    used, n = 0.0, len(sub["players"])
    for x, ball, y in batches(sub, 256, device):
        pred, attn = model(x, ball, temperature=temperature, return_attention=True)
        H += -(attn * (attn + 1e-9).log()).sum(1).mean(1).sum().item()
        usage = attn.mean(2)  # [B, S]
        used += (-(usage * (usage + 1e-9).log()).sum(1)).exp().sum().item()
        pred_std += (pred[:, -1] - x[:, -1]).std(1).norm(dim=-1).sum().item()
        true_std += (y[:, -1] - x[:, -1]).std(1).norm(dim=-1).sum().item()
    return {
        "entropy": H / n / math.log(max(2, usage.shape[1])),
        "slots_used": used / n,
        "motion_spread": pred_std / true_std,
    }


def displacement_loss(pred, y, last_obs):
    """Mean position error + weighted per-waypoint displacement error, in metres."""
    pos = torch.norm((pred - y) * SCALE_M, dim=-1).mean()
    last = last_obs.unsqueeze(1)
    pred_step = torch.diff(torch.cat([last, pred], 1), dim=1)
    true_step = torch.diff(torch.cat([last, y], 1), dim=1)
    vel = torch.norm((pred_step - true_step) * SCALE_M, dim=-1).mean()
    return CONF["POSITION_WEIGHT"] * pos + CONF["VELOCITY_WEIGHT"] * vel


def schedule(epoch, epochs, warmup):
    """Softmax/Sinkhorn temperature 1.0 -> 0.1 and Gumbel noise 1.0 -> 0.2 after warmup."""
    p = max(0.0, (epoch - warmup) / max(1, epochs - warmup))
    return max(0.1, 1.0 - 0.9 * p), max(0.2, 1.0 - 0.8 * p ** 2)


def train_model(model, splits, device, out_path, epochs, lr=CONF["LR"], patience=CONF["PATIENCE"],
                warmup=CONF["WARMUP_EPOCHS"], batch_size=CONF["BATCH"], aux_weight=CONF["ENTROPY_WEIGHT"],
                augment=CONF["AUGMENTATION"], seed=CONF["SEED"], max_batches=None):
    """Train, keep the weights with the best validation jFDE, return (model, checkpoint)."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    generator = torch.Generator().manual_seed(seed)
    best, stale = None, 0

    for epoch in range(epochs):
        temperature, noise = schedule(epoch, epochs, warmup)
        model.train()
        total, count = 0.0, 0
        for x, ball, y in batches(splits["train"], batch_size, device, generator):
            if len(x) < 2 or (max_batches and count >= max_batches):
                break
            if augment:
                x, ball, y = augment_batch(x, ball, y, scale_m=SCALE_M)
            pred = model(x, ball, temperature=temperature, noise_factor=noise)
            loss = displacement_loss(pred, y, x[:, -1])
            aux = model.get_aux_loss() if hasattr(model, "get_aux_loss") else None
            if aux is not None and epoch >= warmup:
                loss = loss + aux_weight * aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, count = total + loss.detach(), count + 1
        scheduler.step()

        model.eval()
        jade, jfde = evaluate(lambda a, b: model(a, b, temperature=temperature), splits["val"], device)
        line = f"epoch {epoch + 1:3d} loss {float(total) / count:.3f} T {temperature:.2f} val jADE {jade:.3f} jFDE {jfde:.3f}"
        if hasattr(model, "slot_attention"):
            d = slot_diagnostics(model, splits["val"], device, temperature)
            line += " | " + " ".join(f"{k} {v:.2f}" for k, v in d.items())
        if best is None or jfde < best["val_jFDE"]:
            # Temperature belongs to the model: evaluating at another one changes the predictions
            best = {"epoch": epoch + 1, "temperature": temperature, "val_jADE": jade, "val_jFDE": jfde,
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            torch.save(best, out_path)
            stale, line = 0, line + " *"
        elif epoch >= warmup:
            stale += 1
        print(line, flush=True)
        if stale >= patience:
            print(f"early stop at epoch {epoch + 1}")
            break

    model.load_state_dict(best["model_state_dict"])
    model.eval()
    return model, best
