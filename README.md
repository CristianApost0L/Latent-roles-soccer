# Latent role forecasting for soccer trajectories

Predict 6 s of motion (6 waypoints, 1 s apart) for 22 players from 6 s of 10 Hz tracking.
Models: slot attention, OrderNN (Sinkhorn), two heuristic orderings, and a TranSPORTmer re-implementation.

## Run

```bash
pip install -r requirements.txt
python scripts/download_data.py raw_data          # about 3.6 GB, public data
python scripts/preprocess.py --raw raw_data --out preprocessed_data_v2
python train.py --data preprocessed_data_v2 --models RolFor_SlotAttention --seeds 42 43 44
```

Results are appended to `runs/results.jsonl`, together with kinematic baselines. `kaggle_train.ipynb` runs the same steps on Kaggle.

## Data

- [SkillCorner open data](https://github.com/SkillCorner/opendata): 10 matches, broadcast tracking; off-screen players are extrapolated.
- [Metrica sample data](https://github.com/metrica-sports/sample-data): 2 matches.
- [DFL / IDSSE](https://doi.org/10.1038/s41597-025-04505-y) (Bassek et al., 2025; data owner Deutsche Fußball Liga, CC-BY 4.0): 7 matches, optical tracking.

`train.py` uses every source; `--sources skillcorner metrica` gives the split of the original notebooks.

With 19 matches, compare models by cross-validation: `python train.py --fold K` for K = 0..4. Every match is tested once,
and `test_by_match` in the results gives per-match errors. `--slots 1` is the slot model without roles.

## Notebooks

`soccer-*.ipynb` and `notebook + models (slides)/` are the original project notebooks, kept as a record.
Their metrics are **not comparable** with `train.py`: they count windows without a target as zero error,
and some use data scaled differently from the metric. Old checkpoints do not load into the current models.
