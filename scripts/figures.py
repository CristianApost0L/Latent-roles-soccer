"""Draw the README and report figures from figure_data.npz (scripts/figure_data.py) and assets/results.json.

    python -m scripts.figures --data figure_data.npz --out assets
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TEAM = ("#257de0", "#f47230")
DARK = {"bg": "#191919", "line": "#474747", "ink": "#efefef", "muted": "#9c9c9c", "team": ("#338ced", "#e76624")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
CREDIT = "Tracking data: Bassek et al. 2025, DFL, CC-BY 4.0"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "path"})


def pitch(ax, color=AXIS, lw=0.9):
    L, W = 52.5, 34
    kw = dict(color=color, lw=lw, zorder=0, solid_capstyle="round")
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    t = np.linspace(0, 2 * np.pi, 90)
    ax.plot(9.15 * np.cos(t), 9.15 * np.sin(t), **kw)
    for s in (-1, 1):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            ax.plot([s * L, s * (L - depth), s * (L - depth), s * L], [-half, -half, half, half], **kw)
    ax.set_xlim(-L - 1.5, L + 1.5)
    ax.set_ylim(-W - 1.5, W + 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=170, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, "pdf", name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def assignments(d, out):
    """One scene under three slot models: who reads which slot. The scene is the least crowded of the first match."""
    models = (("collapsed", "First assignment loss: collapse"), ("soft", "No assignment loss: soft roles"),
              ("sharp", "Per-scene loss, weight 0.1: sharp roles"))
    pos = d["slot_positions"][:int(d["slot_first_match"])]
    gap = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 1e3 * np.eye(22)
    scene = int(gap.min((1, 2)).argmax())
    last, ball = pos[scene], d["slot_balls"][scene]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), gridspec_kw={"height_ratios": [1, 1.1], "hspace": 0.03, "wspace": 0.1})
    for (name, title), top, bottom in zip(models, axes[0], axes[1]):
        a = d[f"slot_{name}_attn"][scene]  # [S, N]
        main = a.argmax(0)
        pitch(top)
        for s in np.unique(main):
            who = np.flatnonzero(main == s)
            c = last[who].mean(0)
            for i in who:
                top.plot([last[i, 0], c[0]], [last[i, 1], c[1]], color=MUTED, lw=1.1, alpha=0.75, zorder=1)
        for i, (x, y) in enumerate(last):
            top.scatter(x, y, s=135, color=TEAM[i >= 11], edgecolor="white", lw=1.5, zorder=3)
            top.text(x, y - 0.1, main[i] + 1, ha="center", va="center", color="white", fontsize=7.5, weight="bold", zorder=4)
        top.scatter(*ball, s=34, color=INK, edgecolor="white", lw=1, zorder=5)
        top.set_title(title, fontsize=11.5, weight="bold", loc="left", pad=16)
        used = d[f"slot_{name}_used"].mean()
        top.text(0, 1.015, f"{used:.1f} of 11 slots used per scene", transform=top.transAxes, color=MUTED, fontsize=9.5)
        order = np.lexsort((main, np.arange(22) >= 11))
        im = bottom.imshow(a[:, order].T, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        bottom.axhline(10.5, color="white", lw=4)
        bottom.set_xticks(range(11), range(1, 12))
        bottom.set_yticks([5, 16], ["Team 1", "Team 2"], rotation=90, va="center")
        bottom.tick_params(length=0)
        bottom.set_xlabel("Slot")
        for sp in bottom.spines.values():
            sp.set_visible(False)
        bottom.set_xticks(np.arange(-0.5, 11), minor=True)
        bottom.set_yticks(np.arange(-0.5, 22), minor=True)
        bottom.grid(which="minor", color="white", lw=1.2)
        bottom.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=axes[1], fraction=0.012, pad=0.015)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.set_label("Assignment (each row sums to 1)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=8) for c in (*TEAM, INK)]
    fig.legend(h, ["Team 1", "Team 2", "Ball"], loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.9, 0.985))
    fig.text(0.125, 0.02, "Number = player's main slot. Lines join the players that share it. Same held-out scene in all columns.  " + CREDIT,
             color=MUTED, fontsize=9)
    save(fig, out, "assignments")


def slot_map(d, out):
    """Where the players of every slot stand, over the held-out scenes."""
    a, pos = d["slot_sharp_attn"], d["slot_positions"]
    share = a[:, :, :11].sum((0, 2)) / a.sum((0, 2))
    size = a.sum((0, 2)) / len(a)
    order = np.argsort(-share)
    fig, axes = plt.subplots(3, 4, figsize=(13, 7.4), gridspec_kw={"hspace": 0.3, "wspace": 0.06})
    bins = (np.linspace(-52.5, 52.5, 36), np.linspace(-34, 34, 24))
    maps = [np.histogram2d(pos[..., 0].ravel(), pos[..., 1].ravel(), bins=bins, weights=a[:, s].ravel())[0] for s in order]
    maps = [m / m.sum() for m in maps]
    top = np.quantile(np.stack(maps), 0.995)
    for ax, s, m in zip(axes.flat, order, maps):
        im = ax.imshow(m.T, extent=(-52.5, 52.5, -34, 34), origin="lower", cmap=BLUES, vmin=0, vmax=top, interpolation="bilinear")
        pitch(ax, color="#9c9c9c", lw=0.7)
        ax.set_title(f"Slot {s + 1}", loc="left", fontsize=10.5, weight="bold", pad=3)
        ax.text(1, 1.02, f"{size[s]:.1f} players, {share[s]:.0%} team 1", transform=ax.transAxes, ha="right", color=MUTED, fontsize=8.5)
    axes.flat[-1].axis("off")
    cax = axes.flat[-1].inset_axes([0.08, 0.55, 0.84, 0.07])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, top])
    cb.ax.set_xticklabels(["never", "often"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    axes.flat[-1].text(0.08, 0.7, "Where the slot's players stand", transform=axes.flat[-1].transAxes, color=MUTED, fontsize=9)
    axes.flat[-1].text(0.08, 0.12, f"{len(a):,} windows, 4 held-out matches\nPer-scene loss, weight 0.1", transform=axes.flat[-1].transAxes,
                       color=MUTED, fontsize=9)
    save(fig, out, "slot_map")
    return share, size


def draw_futures(ax, past, true, pred, colors, line, ink, frame=None, show_true=True, lw=0.8):
    """Observed path, K futures and the truth. frame = number of future steps shown."""
    n = true.shape[0] if frame is None else frame
    pitch(ax, color=line)
    color = lambda i: ink if i == 0 else colors[(i - 1) // 11]
    for i in range(23):
        ax.plot(*past[:, i].T, color=color(i), lw=1.6, alpha=0.55, zorder=2)
        if n:
            for k in range(len(pred)):
                ax.plot(*np.vstack([past[-1:, i], pred[k, :n, i]]).T, color=color(i), lw=lw, alpha=0.22, zorder=1)
        now = past[-1, i] if not n else true[n - 1, i]
        if show_true:
            if n:
                ax.plot(*np.vstack([past[-1:, i], true[:n, i]]).T, color=ink, lw=1.3, zorder=3, alpha=0.9)
            ax.scatter(*now, s=60 if i else 24, color=color(i), edgecolor=ink if i else line, lw=0.9, zorder=4)


def hero(d, out):
    past, true, pred = d["multi_past"], d["multi_true"], d["multi_none_pred"]
    fig = plt.figure(figsize=(8.4, 5.9), facecolor=DARK["bg"])
    ax = fig.add_axes([0.02, 0.07, 0.96, 0.82])
    frames = [("past", t) for t in range(1, 11)] + [("future", n) for n in range(1, 31)] + [("future", 30)] * 14

    def step(f):
        phase, n = frames[f]
        ax.clear()
        if phase == "past":
            pitch(ax, color=DARK["line"])
            for i in range(23):
                c = DARK["ink"] if i == 0 else DARK["team"][(i - 1) // 11]
                ax.plot(*past[:n, i].T, color=c, lw=1.6, alpha=0.6)
                ax.scatter(*past[n - 1, i], s=60 if i else 24, color=c, edgecolor=DARK["ink"], lw=0.9, zorder=4)
        else:
            draw_futures(ax, past, true, pred, DARK["team"], DARK["line"], DARK["ink"], frame=n)
        label.set_text(f"observed  {(n - 10) / 6.25:+.1f} s" if phase == "past" else f"20 joint futures  {n / 6.25:+.1f} s")

    fig.text(0.035, 0.925, "22 players and the ball, 20 possible futures", color=DARK["ink"], fontsize=14, weight="bold")
    label = fig.text(0.965, 0.925, "", color=DARK["muted"], fontsize=11, ha="right")
    fig.text(0.035, 0.03, "White line: what really happened. Match never seen in training. " + CREDIT, color=DARK["muted"], fontsize=8)
    FuncAnimation(fig, step, frames=len(frames)).save(os.path.join(out, "futures.gif"), writer=PillowWriter(fps=9), dpi=100,
                                                      savefig_kwargs={"facecolor": DARK["bg"]})
    plt.close(fig)


def futures(d, out):
    """All futures, then the best and the worst one for the whole scene."""
    past, true, pred = d["multi_past"], d["multi_true"], d["multi_none_pred"]
    err = np.linalg.norm(pred - true, axis=-1).mean((1, 2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.1), gridspec_kw={"wspace": 0.04})
    for ax, ks, title in zip(axes, (range(20), [err.argmin()], [err.argmax()]),
                             ("All 20 futures", f"Closest future, {err.min():.1f} m", f"Farthest future, {err.max():.1f} m")):
        draw_futures(ax, past, true, pred[list(ks)], TEAM, AXIS, INK) if len(ks) > 1 else single(ax, past, true, pred[ks[0]])
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold")
    h = [plt.Line2D([], [], color=c, lw=2) for c in (*TEAM, INK)]
    fig.legend(h, ["Predicted, team 1", "Predicted, team 2", "What really happened"], loc="lower left", ncol=3, frameon=False,
               bbox_to_anchor=(0.118, -0.02))
    fig.text(0.125, -0.06, "4.8 s ahead, metres averaged over 22 players and the ball.  " + CREDIT, color=MUTED, fontsize=9)
    save(fig, out, "futures")


def single(ax, past, true, pred):
    pitch(ax)
    for i in range(23):
        c = INK if i == 0 else TEAM[(i - 1) // 11]
        ax.plot(*np.vstack([past[-1:, i], true[:, i]]).T, color=INK, lw=1.1, alpha=0.8, zorder=2)
        ax.plot(*np.vstack([past[-1:, i], pred[:, i]]).T, color=c, lw=2, zorder=3, ls=(0, (2, 1.2)) if i == 0 else "-")
        ax.scatter(*pred[-1, i], s=46 if i else 22, color=c, edgecolor="white", lw=1, zorder=4)


def role_futures(d, out):
    """Main role of every player in four futures of one scene."""
    past, pred, roles = d["multi_past"], d["multi_roles_pred"], d["multi_roles_roles"]  # roles [K, S, N]
    main = roles.argmax(1)
    usual = np.array([np.bincount(main[:, i], minlength=11).argmax() for i in range(22)])
    moved = (main != usual).sum(1)
    ks = np.argsort(-moved, kind="stable")[[0, 6, 13, 19]]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={"wspace": 0.04, "hspace": 0.1})
    for ax, k in zip(axes.flat, ks):
        pitch(ax)
        for i in range(22):
            end, change = pred[k, -1, i + 1], main[k, i] != usual[i]
            c = TEAM[i >= 11]
            ax.plot(*np.vstack([past[-1:, i + 1], pred[k, :, i + 1]]).T, color=c, lw=1.4, alpha=0.7, zorder=1)
            ax.scatter(*end, s=150, color=c if change else "white", edgecolor=c, lw=1.6, zorder=3)
            ax.text(end[0], end[1] - 0.1, main[k, i] + 1, ha="center", va="center", fontsize=8, weight="bold",
                    color="white" if change else INK, zorder=4)
        ax.set_title(f"Future {k + 1}: {moved[k]} of 22 change role", loc="left", fontsize=11.5, weight="bold")
    fig.text(0.125, 0.065, "Number = main role in that future. Filled = differs from the player's most frequent role over the 20 futures. "
             "\n"
             "Futures ranked by changes: 1st, 7th, 14th, 20th.  " + CREDIT, color=MUTED, fontsize=9)
    save(fig, out, "role_futures")


def cross_validation(r, out):
    cv = {k: np.array(v)[:, 1] for k, v in r["cv"].items()}
    rows = (("soft", "11 slots, soft roles"), ("w0.1", "11 slots, loss 0.1 (sharp)"), ("ordernn", "OrderNN (Sinkhorn)"),
            ("physics", "Physics ordering"), ("w0.3", "11 slots, loss 0.3 (sharper)"), ("buggy", "11 slots, collapsed"))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for y, (key, name) in enumerate(rows):
        diff = cv[key] - cv["slot1"]
        lo, hi = np.quantile(rng.choice(diff, (10000, len(diff))).mean(1), [0.025, 0.975])
        ax.scatter(diff, y + rng.uniform(-0.16, 0.16, len(diff)), s=20, color="#9dc8f7", lw=0, zorder=2)
        ax.plot([lo, hi], [y, y], color="#1757ac", lw=2.5, zorder=3, solid_capstyle="round")
        ax.scatter(diff.mean(), y, s=70, color="#1757ac", edgecolor="white", lw=1.5, zorder=4)
        ax.text(1.02, y, f"{diff.mean():+.3f}", transform=ax.get_yaxis_transform(), va="center", color=INK)
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(rows)), [n for _, n in rows], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"jFDE minus the model without roles ({cv['slot1'].mean():.3f} m), metres. Left is better.")
    ax.text(1.02, 1.03, "mean", transform=ax.transAxes, color=MUTED)
    ax.set_title("Do latent roles help? 19 matches, each tested once", loc="left", fontsize=12, weight="bold", pad=22)
    ax.text(0, 1.03, "Light dots: matches. Dark dot and bar: mean and 95% interval over matches. One seed.", transform=ax.transAxes,
            color=MUTED, fontsize=9)
    save(fig, out, "cross_validation")


def benchmark(r, out):
    rows = r["unseen"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, key, title, sub in zip(axes, ("sade_min", "ade_min"), ("Whole scene (SADE min)", "Each player alone (ADE min)"),
                                   ("best of 20 futures, one choice for the scene", "best of 20 futures, one choice per player")):
        v = [row[key] for row in rows]
        ax.barh(range(len(rows)), v, height=0.5, color=["#257de0" if row["ours"] else AXIS for row in rows])
        for y, x in enumerate(v):
            ax.text(x + 0.05, y, f"{x:.2f}", va="center", color=INK, weight="bold" if x == min(v) else "normal")
        ax.set_yticks(range(len(rows)), [row["name"] for row in rows], color=INK)
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=20)
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=MUTED, fontsize=9)
        ax.set_xlim(0, 4.3)
        ax.set_xticks(range(5))
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Error in metres, lower is better")
    axes[0].invert_yaxis()
    save(fig, out, "benchmark")


def architecture(_, out):
    """Block diagram of the multi-future model, in rows so that it stays readable on a phone."""
    fig, ax = plt.subplots(figsize=(9.6, 5))
    ax.set_xlim(0, 97)
    ax.set_ylim(0, 50)
    ax.axis("off")
    W, H = 20, 11
    boxes = {"past": (1, 35, "Past positions", "22 players + ball"), "time": (26, 35, "Temporal encoder", "one path per agent"),
             "agents": (51, 35, "Attention", "between agents"), "modes": (76, 35, "20 learned modes", "one per future"),
             "slots": (51, 18, "Slot attention", "11 roles, optional"), "decoder": (76, 18, "Joint decoder", "attention between\nagents and futures"),
             "motion": (76, 1, "Correction", "of damped velocity"), "out": (51, 1, "20 joint futures", "4.8 s, whole scene")}
    for key, (x, y, title, sub) in boxes.items():
        end, optional = key in ("past", "out"), key == "slots"
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=1.4", lw=1.6,
                                    fc="#257de0" if end else "white" if optional else "#e9f2fd",
                                    ec="#f47230" if optional else "#257de0", ls=(0, (4, 2)) if optional else "-"))
        ax.text(x + W / 2, y + H * 0.7, title, ha="center", va="center", weight="bold", fontsize=11.5, color="white" if end else INK)
        ax.text(x + W / 2, y + H * 0.32, sub, ha="center", va="center", fontsize=9.5, color="white" if end else MUTED, linespacing=1.1)

    def arrow(a, b, color=MUTED, ls="-"):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls, shrinkA=2, shrinkB=2, mutation_scale=13))
    for x in (21, 46, 71):
        arrow((x, 40.5), (x + 5, 40.5))
    arrow((86, 35), (86, 29))
    arrow((86, 18), (86, 12))
    arrow((76, 6.5), (71, 6.5))
    arrow((61, 35), (61, 29), "#f47230", "--")
    arrow((71, 23.5), (76, 23.5), "#f47230", "--")
    ax.text(49, 23.5, "Roles: one assignment per\nscene, or one per future", ha="right", va="center", color=MUTED, fontsize=9.5)
    save(fig, out, "architecture")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="figure_data.npz")
    ap.add_argument("--out", default="assets")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "pdf"), exist_ok=True)
    d = dict(np.load(args.data, allow_pickle=False))
    with open(os.path.join(args.out, "results.json"), encoding="utf-8") as f:
        r = json.load(f)
    todo = {"assignments": d, "slot_map": d, "futures": d, "role_futures": d, "hero": d, "cross_validation": r, "benchmark": r,
            "architecture": None}
    for name, arg in todo.items():
        if not args.only or name in args.only:
            globals()[name](arg, args.out)
            print(name, flush=True)


if __name__ == "__main__":
    main()
