# Latent role forecasting for soccer trajectories

Predict 6 s of motion (6 waypoints, 1 s apart) for 22 players from 6 s of 10 Hz tracking.
Models: slot attention, OrderNN (Sinkhorn), two heuristic orderings, and a TranSPORTmer re-implementation.

## Run

```bash
pip install -r requirements.txt
python scripts/download_data.py raw_data          # about 1 GB, public SkillCorner + Metrica data
python scripts/preprocess.py --raw raw_data --out preprocessed_data_v2
python train.py --data preprocessed_data_v2 --models RolFor_SlotAttention --seeds 42 43 44
```

Results are appended to `runs/results.jsonl`, together with kinematic baselines. `kaggle_train.ipynb` runs the same steps on Kaggle.

## Notebooks

`soccer-*.ipynb` and `notebook + models (slides)/` are the original project notebooks, kept as a record.
Their metrics are **not comparable** with `train.py`: they count windows without a target as zero error,
and some use data scaled differently from the metric. Old checkpoints do not load into the current models.
