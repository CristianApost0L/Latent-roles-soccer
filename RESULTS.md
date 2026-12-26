# Results

All tables behind the [README](README.md). Errors are in metres, lower is better.

## Do latent roles help? Cross-validation over 19 matches

Cross-validation, 40 epochs, one seed, mean over the 19 test matches, metres:

| Model | jADE | jFDE |
|---|---|---|
| Slot attention, 11 slots, no assignment loss (`--aux-weight 0`, the default) | 3.420 | 6.771 |
| Slot attention, 11 slots, `--aux-weight 0.1` | 3.434 | 6.797 |
| Slot attention, 1 slot (no roles) | 3.435 | 6.795 |
| OrderNN | 3.436 | 6.799 |
| Physics ordering | 3.450 | 6.832 |
| Slot attention, 11 slots, `--aux-weight 0.3` | 3.488 | 6.891 |
| Slot attention, 11 slots, first version of the assignment loss (weight 0.1) | 3.565 | 7.017 |

The assignment loss (`--aux-weight`) pushes every player towards one slot and spreads each scene over the slots. The last
row is not a test of sharp roles: that first version measured slot usage over the batch, so it was also satisfied by putting
all players of a scene in the same slot (1.0-2.2 slots per scene in the four folds where the loss acted). The current loss
measures usage inside each scene and gives 8-9 slots per scene:

| `--aux-weight` | Normalised entropy | jFDE minus 1 slot | jFDE minus weight 0 |
|---|---|---|---|
| 0 (soft roles) | 0.81-0.87 | -0.024 | |
| 0.1 (fairly sharp) | 0.04-0.24 | +0.002, 95% interval -0.012 to 0.015 | +0.026, worse in 17/19 matches |
| 0.3 (sharp) | below 0.01 | +0.096, worse in 19/19 matches | +0.120, worse in 19/19 matches |

So sharp roles lose the small gain of soft ones, and forcing them harder costs accuracy (one seed; the loss weight changes
together with the sharpness, so the two effects are not separated). The gain of soft roles over 1 slot is 0.011 m with a
second seed (mean of the two 0.018 m, 95% interval over matches 0.010-0.025, all 10 fold and seed pairs in favour):
consistent, but only 0.3% of the error. In this model the slots are the only path between players, and `--slots 1` is a
pooling of the whole scene: without that context jFDE rises by about 1.7-1.9 m, while giving all players the same context
costs the soft model 0.01-0.03 m.

## Bundesliga benchmark, 20 futures

SADE and SFDE choose the best future for the whole scene, ADE and FDE one per agent. "avg" is the mean over the futures.

Official test set, 20 futures, metres. "Published" is the table of the JointDiff repository; MoFlow and CausalTraj trained by us are one seed,
the multi-future model the mean of three; the checkpoint is chosen on validation scenes:

| Model | SADE min/avg | SFDE min/avg | ADE min | FDE min |
|---|---|---|---|---|
| Damped velocity | 4.04 | 8.67 | | |
| MoFlow, published | 2.51 / 4.21 | 5.08 / 9.24 | 1.47 | 2.74 |
| MoFlow, our training, loss per agent | 2.53 / 4.58 | 5.01 / 10.00 | 1.37 | 2.28 |
| MoFlow, our training, loss per scene | 2.31 / 3.83 | 4.58 / 8.67 | 1.49 | 2.47 |
| CausalTraj, our training | 3.62 / 4.62 | 7.70 / 10.61 | 2.05 | 3.42 |
| JointDiff, published | 2.47 / 3.66 | 5.02 / 8.29 | 1.46 | 2.56 |
| Multi-future, no roles | 2.03 / 3.07 | 4.22 / 7.21 | 1.45 | 2.62 |
| Multi-future, 11 roles shared by the futures | 2.04 / 3.07 | 4.25 / 7.21 | 1.45 | 2.64 |
| Multi-future, 11 roles chosen per future | 2.04 / 3.08 | 4.26 / 7.24 | 1.45 | 2.63 |

With roles chosen per future, a player's main role differs in 41% of the pairs of futures, but fixing one role for all
futures changes SADE min by at most 0.012 m: roles do vary, and the error does not depend on it.

The published split deals scenes at random: train and test share the same 7 DFL matches, and 89% of the test
scenes start or end where a train scene ends or starts. Use `--protocol official` to compare with published numbers and
`--protocol match` to measure generalisation to new matches. Models trained by `train.py` on DFL matches have seen
these scenes, so they must not be evaluated on this test set.

Unseen matches (`--protocol match`), mean over test matches 0, 2, 3, 4, 5 and 6, metres. Multi-future rows with roles and
"no roles" are two seeds, all others one:

| Model | SADE min/avg | SFDE min/avg | ADE min | FDE min |
|---|---|---|---|---|
| Damped velocity | 4.06 | 8.70 | | |
| CausalTraj, our training (matches 0, 2, 3, 4 only) | 3.73 / 4.73 | 7.95 / 10.90 | 2.12 | 3.60 |
| MoFlow, half-turn augmentation | 2.34 / 3.90 | 4.62 / 8.82 | 1.49 | 2.46 |
| MoFlow, full augmentation | 2.19 / 3.74 | 4.39 / 8.55 | 1.37 | 2.25 |
| Multi-future, no roles | 2.03 / 3.06 | 4.21 / 7.18 | 1.43 | 2.56 |
| Multi-future, 11 roles shared by the futures | 2.03 / 3.06 | 4.22 / 7.17 | 1.43 | 2.56 |
| Multi-future, 11 roles chosen per future | 2.04 / 3.06 | 4.22 / 7.18 | 1.43 | 2.55 |
| No roles, half-turn augmentation | 2.11 / 3.13 | 4.37 / 7.28 | 1.49 | 2.67 |
| No roles, no augmentation | 2.21 / 3.21 | 4.56 / 7.43 | 1.57 | 2.86 |
| No roles, no attention between futures | 2.04 / 3.06 | 4.22 / 7.17 | 1.44 | 2.58 |
| No roles, no velocity anchor | 2.04 / 3.06 | 4.22 / 7.18 | 1.44 | 2.57 |

Full augmentation (flips and team swap) is ours and also helps MoFlow, so about half of the 0.30 m gap in SADE min to the
original MoFlow recipe comes from it. With the same augmentation the multi-future model is better on the scene metrics in
6/6 matches (SADE min by 0.16 m), and MoFlow is better on the per-player ones (ADE min, FDE min). Attention between futures
and the velocity anchor make no measurable difference.
