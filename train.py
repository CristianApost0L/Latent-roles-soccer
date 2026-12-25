"""
Train and evaluate one or more models.

    python train.py --data preprocessed_data_v2 --models RolFor_SlotAttention --seeds 42 43 44
"""
import argparse
import json
import os
import time

import torch

from models.RolFor_Ball_Distance import RolFor_Ball_Distance
from models.RolFor_OrderNN import RolFor_OrderNN
from models.RolFor_Physics_Formation import RolFor_Physics_Formation
from models.RolFor_SlotAttention import RolFor_SlotAttention
from models.SetAttentionBlock import TranSPORTmer
from scripts.trainer import evaluate, evaluate_by_match, evaluate_detected, kinematic_baselines, load_splits, slot_diagnostics, train_model
from src.constants import CONF
from src.utils import set_seed

MODELS = {m.__name__: m for m in (RolFor_SlotAttention, RolFor_OrderNN, RolFor_Physics_Formation,
                                  RolFor_Ball_Distance, TranSPORTmer)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="preprocessed_data_v2")
    ap.add_argument("--sources", nargs="+", default=["skillcorner", "metrica", "dfl"],
                    help="use `skillcorner metrica` for the split of the original notebooks")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[CONF["SEED"]])
    ap.add_argument("--epochs", type=int, default=CONF["EPOCHS"])
    ap.add_argument("--fold", type=int, choices=range(5), help="cross-validation fold used as test set")
    ap.add_argument("--slots", type=int, default=CONF["SLOT_NUM"])
    ap.add_argument("--aux-weight", type=float,
                    help=f"assignment loss; default 0 for RolFor_SlotAttention, {CONF['ENTROPY_WEIGHT']} for the others")
    ap.add_argument("--max-batches", type=int, help="stop each epoch early (smoke tests)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits(args.data, sources=args.sources, fold=args.fold)  # the split never changes with the training seed
    for name, s in splits.items():
        print(f"{name}: {len(s['players'])} windows from {s['files']}")
    print("device:", device)

    def record(row):
        row["fold"] = args.fold
        print(json.dumps(row), flush=True)
        with open(os.path.join(args.out, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    for name, predict in kinematic_baselines().items():
        row = {"model": name}
        for part in ("val", "test"):
            row[f"{part}_jADE"], row[f"{part}_jFDE"] = evaluate(predict, splits[part], device)
        row["test_seen_ADE"], row["test_seen_FDE"] = evaluate_detected(predict, splits["test"], device)
        row["test_by_match"] = evaluate_by_match(predict, splits["test"], device)
        record(row)

    for name in args.models:
        for seed in args.seeds:
            set_seed(seed)
            kwargs = {"hidden_dim": CONF["HIDDEN_DIM"], "pred_len": CONF["pred_len"]}
            if name == "RolFor_SlotAttention":
                kwargs["num_slots"] = args.slots
            # Forcing sharp slots raised the test error in 19 of 19 matches (README, cross-validation)
            aux_weight = args.aux_weight
            if aux_weight is None:
                aux_weight = 0.0 if name == "RolFor_SlotAttention" else CONF["ENTROPY_WEIGHT"]
            tag = f"{name}_s{args.slots}" if name == "RolFor_SlotAttention" else name
            print(f"\n=== {tag} seed {seed}")
            start = time.time()
            model, best = train_model(MODELS[name](**kwargs), splits, device,
                                      os.path.join(args.out, f"{tag}_seed{seed}.pth"), args.epochs,
                                      seed=seed, aux_weight=aux_weight, max_batches=args.max_batches)
            t = best["temperature"]
            row = {"model": tag, "seed": seed, "aux_weight": aux_weight, "epoch": best["epoch"], "temperature": t,
                   "val_jADE": best["val_jADE"], "val_jFDE": best["val_jFDE"]}
            predict = lambda a, b: model(a, b, temperature=t)
            row["test_jADE"], row["test_jFDE"] = evaluate(predict, splits["test"], device)
            row["test_seen_ADE"], row["test_seen_FDE"] = evaluate_detected(predict, splits["test"], device)
            row["test_by_match"] = evaluate_by_match(predict, splits["test"], device)
            if hasattr(model, "slot_attention"):
                row.update(slot_diagnostics(model, splits["test"], device, t))
            row["minutes"] = round((time.time() - start) / 60, 1)
            record(row)


if __name__ == "__main__":
    main()
