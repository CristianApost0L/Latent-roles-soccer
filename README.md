# Where will 22 players go next?

**Joint trajectory forecasting for soccer, and an honest test of latent roles.**
From a few seconds of tracking data, the model draws 20 possible futures for both teams and the ball together.

**Cristian Apostol** and **Amin Soykat** · Advanced Machine Learning, Sapienza University of Rome

![20 joint futures predicted for 22 players and the ball](assets/futures.gif)

| 2.03 m | 6 of 6 | 19 matches | 41% |
|---|---|---|---|
| mean error of the best joint future over 4.8 s, on matches never seen in training | test matches where it beats MoFlow on whole-scene error, with the same augmentation | public tracking data, cross-validated by match | pairs of futures in which a player's main role changes |

## What we found

1. **Slots learn the pitch on their own.** Without any position label, slot attention finds the goalkeeper areas and the zones of each team.
2. **Roles barely improve the forecast.** Soft roles reduce the final error by 0.3%. Sharp roles give no gain, and forcing them harder makes it worse.
3. **Scene context is what counts.** Remove it and the final error grows by 1.7-1.9 m. Give every player the same context and it grows by 0.01-0.03 m.
4. **Predicting whole scenes pays off.** The multi-future model has the lowest whole-scene error of the models we trained. MoFlow is better when each player is scored alone.

## Slots that learn positions

Each panel shows where the players of one slot stand, on four held-out matches. Slots 10 and 1 cover the two goalkeeper areas,
whichever team defends them. Eight of the other nine take players almost only from one team.

![Position of the players of every slot](assets/slot_map.png)

## The collapse, and the fix

The first assignment loss looked healthy: over a batch, all slots were used. Inside a scene, though, the players shared one or two slots.
Measuring slot usage per scene fixes it: a scene now uses 8-9 slots on average, with clear assignments.

![Assignments of three slot models on the same scene](assets/assignments.png)

## Do roles help the forecast?

Every match is tested once by a model that never saw it. Soft roles are slightly better than no roles; everything else ties or loses.

![Difference from the model without roles for every match](assets/cross_validation.png)

## Twenty futures, one scene

Each future is one consistent scene: players and ball move together. This scene was chosen by rule, not by hand: median error, most movement.

![All futures, the closest and the farthest](assets/futures.png)

Whole matches are held out, and MoFlow is also trained with our stronger augmentation, which closes about half of the gap:

![Error of the multi-future models on unseen matches](assets/benchmark.png)

Bold marks the lowest error. CausalTraj is our reproduction: one seed, four matches.

### Roles can change between futures

With `--roles per_future` every future assigns the players again. Roles do move, but the error stays the same.

![Main role of every player in four futures](assets/role_futures.png)

## How it works

```mermaid
flowchart LR
    A["Past positions<br/>22 players + ball"] --> B["Temporal encoder<br/>one per agent"]
    B --> C["Attention<br/>between agents"]
    C --> D["Slot attention<br/>11 latent roles<br/>(optional)"]
    C --> E["20 learned modes"]
    D -. "shared or per future" .-> E
    E --> F["Attention between agents<br/>and between futures"]
    F --> G["Correction of damped<br/>constant velocity"]
    G --> H["20 joint futures"]
```

The best future of the scene receives the loss, so futures specialise while staying coherent across players.
The one-future models (`RolFor_SlotAttention`, `RolFor_OrderNN` and two heuristic orderings) follow
[RolFor](https://arxiv.org/abs/2304.08272) and predict 6 s from 6 s.

All tables, ablations and caveats: **[RESULTS.md](RESULTS.md)**.

## Quick start

```bash
pip install -r requirements.txt
python scripts/download_data.py raw_data          # about 3.6 GB, public data
python scripts/preprocess.py --raw raw_data --out preprocessed_data_v2
python train.py --data preprocessed_data_v2 --models RolFor_SlotAttention --seeds 42 43 44
```

| Goal | Command |
|---|---|
| Cross-validation, fold K = 0..4 | `python train.py --fold K` |
| Model without roles | `python train.py --models RolFor_SlotAttention --slots 1` |
| Sharp roles | `python train.py --models RolFor_SlotAttention --aux-weight 0.1` |
| Multi-future model | `python -m benchmark.train_multifuture` (`--slots 11 --roles per_future` for roles) |
| Tests | `python -m pytest tests` |
| Figures of this page | `python -m scripts.figure_data --help`, then `python -m scripts.figures` |

Results are appended to `runs/results.jsonl`, together with kinematic baselines. `kaggle_train.ipynb` runs the same steps on Kaggle.

<details>
<summary><b>Benchmark setup (JointDiff Bundesliga, MoFlow, CausalTraj)</b></summary>

`benchmark/` compares with published models: 10 observed and 30 predicted frames at 6.25 Hz, 23 agents, 20 futures.
Data come from the [JointDiff repository](https://github.com/guillem-cf/JointDiff), which states no license, so they are not stored here.

```bash
pip install gdown easydict einops pyyaml tqdm GitPython matplotlib scipy
mkdir -p benchmark_data/bundesliga
gdown 1ooPz6uK5bLoy2vNcEazzzBnQ2k4v9oIU -O benchmark_data/bundesliga/train.npy
gdown 1YVzwW5gRAsz6Dx0aYhvD2_-TrbwVXzO8 -O benchmark_data/bundesliga/test.npy
python -m benchmark.bundes                              # kinematic baselines
python -m benchmark.locate_scenes --raw raw_data        # match and time of every scene (needs the DFL raw data)

git clone https://github.com/DSL-Lab/MoFlow && git -C MoFlow checkout f1b89b0
git -C MoFlow apply "$PWD/benchmark/moflow_agents.patch"
python -m benchmark.train_moflow --moflow MoFlow        # --protocol match --test-match 0 for unseen matches
```

CausalTraj states no license either, so only the training script is here:

```bash
git clone https://github.com/causaltraj/causal-traj && git -C causal-traj checkout 925750f
python -m benchmark.train_causaltraj --causaltraj causal-traj
```

Our multi-future model is `python -m benchmark.train_multifuture` (`--slots 11` adds latent roles,
`--roles per_future` lets every future assign them again).

</details>

## Data

- [SkillCorner open data](https://github.com/SkillCorner/opendata): 10 matches, broadcast tracking; off-screen players are extrapolated.
- [Metrica sample data](https://github.com/metrica-sports/sample-data): 2 matches.
- [DFL / IDSSE](https://doi.org/10.1038/s41597-025-04505-y) (Bassek et al., 2025; data owner Deutsche Fußball Liga, CC-BY 4.0): 7 matches, optical tracking.

`train.py` uses every source; `--sources skillcorner metrica` gives the split of the original notebooks. Data and weights are not in this repository.

## Limits

- Accuracy is measured on 19 matches (6 for the multi-future test), and several results use one seed. RESULTS.md says which.
- JointDiff was not retrained here, so its published numbers are in RESULTS.md but not in the chart.
- `soccer-*.ipynb` and `notebook + models (slides)/` are the original project notebooks, kept as a record. Their metrics are
  **not comparable** with `train.py`, and their checkpoints do not load into the current models.
