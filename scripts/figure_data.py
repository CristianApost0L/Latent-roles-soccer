"""Run trained checkpoints on held-out scenes and save what scripts/figures.py draws.

    python -m scripts.figure_data --data preprocessed_data_v2 --test-files dfl_2.pt match_7.pt \
        --slot soft=soft.pth --slot sharp=sharp.pth \
        --bundes benchmark_data/bundesliga --test-match 0 --multi none=mf.pt --multi roles=mf_roles.pt

--test-files must be matches the slot checkpoints were not trained on (the test fold), and
--test-match the match held out by the multi-future checkpoints. The multi-future scene is picked by a
rule that does not look for good results: among scenes with a median error, the one with most motion.
"""
import argparse
import os

import numpy as np
import torch

from benchmark.bundes import OBS, load_scenes, scene_errors
from models.MultiFuture import MultiFuture
from models.RolFor_SlotAttention import RolFor_SlotAttention
from scripts.trainer import SCALE_M


def median_scene(error, motion, band=0.1):
    """Scene with the most motion among those whose error is within the middle `band` of the ranking."""
    rank = np.argsort(np.argsort(error)) / (len(error) - 1)
    return int(np.argmax(np.where(np.abs(rank - 0.5) <= band / 2, motion, -np.inf)))


@torch.no_grad()
def slots(args, out):
    parts = [torch.load(os.path.join(args.data, "dfl" if f.startswith("dfl") else "metrica" if f.startswith("game") else "skillcorner", f),
                        map_location="cpu", weights_only=True) for f in args.test_files]
    x, ball, y = (torch.cat([p[k][::args.stride] for p in parts]) for k in ("players", "ball", "target_players"))
    out.update(slot_positions=x[:, -1].numpy() * SCALE_M, slot_balls=ball[:, -1].numpy() * SCALE_M,
               slot_first_match=len(parts[0]["players"][::args.stride]))
    for item in args.slot:
        name, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = RolFor_SlotAttention(num_slots=ck["model_state_dict"]["slot_attention.slots_mu"].shape[1])
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        preds, attns = zip(*(m(x[i:i + 128], ball[i:i + 128], temperature=ck["temperature"], return_attention=True)
                             for i in range(0, len(x), 128)))
        pred, attn = torch.cat(preds), torch.cat(attns)
        err = torch.norm((pred - y) * SCALE_M, dim=-1)
        usage = attn.mean(2)
        used = (-(usage * (usage + 1e-9).log()).sum(1)).exp()
        out.update({f"slot_{name}_attn": attn.numpy(), f"slot_{name}_used": used.numpy()})
        print(f"{name}: jFDE {err[:, -1].mean():.3f}, slots per scene {used.mean():.2f}")


@torch.no_grad()
def multi(args, out):
    test = load_scenes(args.bundes, "match", test_match=args.test_match)["test"]
    past, gt = test[:, :OBS], test[:, OBS:]
    chosen = None
    for item in args.multi:
        name, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        a = ck["args"]
        if a["protocol"] != "match" or a["test_match"] != args.test_match:
            raise ValueError(f"{path} was not trained with match {args.test_match} held out")
        m = MultiFuture(dim=a["dim"], num_slots=a["slots"], roles=a["roles"], dropout=a["dropout"])
        m.load_state_dict(ck["model"])
        m.eval()
        if chosen is None:
            err = torch.cat([scene_errors(m(p), g)["sade_min"] for p, g in zip(past.split(64), gt.split(64))])
            motion = (gt[:, -1, 1:] - past[:, -1, 1:]).norm(dim=-1).mean(1)
            chosen = median_scene(err.numpy(), motion.numpy())
            out.update(multi_past=past[chosen].numpy(), multi_true=gt[chosen].numpy(), multi_scene=chosen)
            print(f"{name}: SADE min {err.mean():.3f} on {len(err)} scenes, chosen scene {chosen} with {err[chosen]:.3f}")
        out[f"multi_{name}_pred"] = m(past[chosen:chosen + 1])[0].numpy()
        if m.role_attention is not None:
            out[f"multi_{name}_roles"] = m.role_attention[0].numpy()  # [K, S, N] or [S, N]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="preprocessed_data_v2")
    ap.add_argument("--test-files", nargs="+", required=True)
    ap.add_argument("--slot", action="append", required=True, metavar="NAME=CHECKPOINT")
    ap.add_argument("--stride", type=int, default=10, help="keep one window in STRIDE: neighbours overlap")
    ap.add_argument("--bundes", default="benchmark_data/bundesliga")
    ap.add_argument("--test-match", type=int, default=0)
    ap.add_argument("--multi", action="append", required=True, metavar="NAME=CHECKPOINT")
    ap.add_argument("--out", default="figure_data.npz")
    args = ap.parse_args()
    out = {}
    slots(args, out)
    multi(args, out)
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
