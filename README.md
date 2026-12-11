# Predicting Fantasy Points with a Transformer (MSML612)

A Transformer encoder that predicts an NFL skill-position player's (**WR, TE, RB**)
**next-season half-PPR fantasy points** from their previous three seasons of statistics. One
**shared** model covers all three positions, using a learned position embedding. It is
benchmarked against naive history baselines and against **FantasyPros preseason
projections**, an industry-standard expert consensus.

## Project layout

```
├── configs/
│   └── best_params.json                       # hyperparameters chosen by the validation search
├── data/
│   ├── fantasy_data.csv                       # player-season stats, 1970–2024 (Pro Football Reference)
│   └── fantasypros_projections_2022_2024.csv  # FantasyPros preseason projections (baseline)
├── notebooks/
│   └── FinalProject.ipynb                     # original exploratory Colab notebook (reference only)
|   └── FantasyPros_API_Scraping.ipynb         # notebook used to scrape for FantasyPros projection data to compare our model results against
├── src/fantasy_wr/
│   ├── config.py        # paths, feature list, chronological splits, TrainConfig defaults
│   ├── data.py          # 3-season sliding windows (WR/TE/RB), splits, scaling, DataLoaders
│   ├── projections.py   # FantasyPros loading + name matching to the stats data
│   ├── baselines.py     # previous-season and 3-season-average baselines
│   ├── model.py         # FantasyTransformer (optional position embedding)
│   ├── train.py         # per-position target transforms, LR schedule, early stopping, FittedModel
│   ├── tune.py          # target/loss ablation + random hyperparameter search (validation only)
│   ├── evaluate.py      # MAE / RMSE / bias / R² / Spearman, per-season & per-tier tables
│   ├── plots.py         # learning curves, actual-vs-predicted, MAE by tier
│   └── cli.py           # end-to-end pipeline (`python -m fantasy_wr`)
├── tests/               # pytest unit tests (synthetic data, ~3 s)
├── outputs/             # generated metrics, predictions, plots, checkpoints (git-ignored)
├── pyproject.toml
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
# Final run: tuned hyperparameters, WR/TE/RB, 5-seed ensemble, refit on train+val
# (~1.5 min on CPU)
python -m fantasy_wr --params configs/best_params.json

python -m fantasy_wr --positions WR TE                # train/evaluate on a subset of positions
python -m fantasy_wr --seeds 1 --epochs 5 --quiet     # quick smoke run

# Model selection (validation split only)
python -m fantasy_wr.tune ablation --seeds 5          # target/loss ablation
python -m fantasy_wr.tune search --trials 30          # random search -> outputs/tuning/best_params.json

pytest
```

Any hyperparameter flag (`--lr`, `--epochs`, `--target-mode`, `--loss`, `--seeds`, `--no-refit`, …)
overrides `--params`, which overrides the defaults in `config.TrainConfig`. Run
`python -m fantasy_wr --help` for the full list.

`--device auto` picks CUDA if available, otherwise CPU. MPS is about 3× slower than CPU for a
model this small, but can be forced with `--device mps`.

### Outputs

Every table is indexed by position (`Pos`) and model.

| File | Contents |
|---|---|
| `metrics_val.csv` | Ensemble vs. history baselines on validation (2019–2021) |
| `metrics_test_all.csv` | Same, on every test sequence (2022–2024) |
| `metrics_test_vs_fantasypros.csv` | Head-to-head including FantasyPros, on test players FantasyPros projected |
| `mae_by_season_vs_fantasypros.csv` / `mae_by_range_vs_fantasypros.csv` | MAE per season / per scoring tier |
| `members_test.csv` | Test metrics for each individual ensemble member (seed spread) |
| `predictions_{val,test}.csv` | Per-player predictions from every model |
| `history.csv`, `learning_curves.png` | Per-seed training/validation curves |
| `actual_vs_predicted_test.png`, `mae_by_range_test.png` | Test-set comparison plots, one row/panel per position |
| `model.pt` | All ensemble members (weights, input scaler, target transform) + config |
| `tuning/` | Ablation and search tables, `best_params.json` |

## Methodology

**Examples.** For every WR, TE and RB with ≥4 consecutive seasons (2000–2024), a sliding window
takes three consecutive seasons × 31 features as input: usage, receiving, rushing volume and
efficiency, per-game rates, VORP and half-PPR points. The target is half-PPR points in the
following season, and the example's position is the player's position that season.

Seasons at any of the three positions count toward a window, so a WR listed at RB for one year
keeps a continuous history. Windows spanning a missed season, or a season at QB, are skipped.
QBs are excluded because their points come mostly from passing, which the features don't
cover.

**Splits.** These are chronological by target season, so there is no look-ahead:

| Split | Target seasons | WR | TE | RB | Total |
|---|---|---|---|---|---|
| Train | 2003–2018 | 1,420 | 824 | 1,196 | 3,440 |
| Validation | 2019–2021 | 292 | 174 | 215 | 681 |
| Test | 2022–2024 | 334 | 189 | 225 | 748 |

Input features and the target transform are fit on the training rows only (train + val for the
refit).

**Model.** Each input season is one token:

    token = Linear(31 → d_model)(stats) + season-order embedding [+ position embedding (WR/TE/RB)]

The tokens pass through a Transformer encoder (GELU), are mean-pooled across seasons, and an
MLP regression head produces the prediction. One network is trained on all three positions.
The position embedding is per season, so a position switch inside the window is visible to
the model.

Separate per-position models were tried during development and tied the shared model (see
Results), so only the shared model is kept.

**Target and objective.**
- *Change-from-last-season target* (`target_mode="residual"`): the network predicts the
  standardized change `next season − last season`, and last season's points are added back
  at prediction time. Previously, the raw-points target capped predictions at about 190
  points, so elite receivers were systematically under-predicted.
- *Per-position standardization*: the mean and standard deviation of that change are computed
  separately for WR, TE and RB. Otherwise RBs' larger year-to-year swings would dominate the
  shared loss, and TEs' smaller scale would barely register.
- *Huber loss* (in standardized units) limits the pull of large outliers, such as
  injury-shortened seasons.

**Training.**
- AdamW with a 5-epoch linear warmup, then cosine decay to 5% of peak LR.
- Gradient clipping at 1.0.
- Early stopping on validation **MAE** (patience 15), with the best weights restored.

**Evaluation protocol.**
1. Train 5 seeds on train, early-stopped on validation. Their averaged predictions give the
   validation metrics.
2. Retrain 5 seeds on train + validation for the median best epoch.
3. Average their predictions on test. Ensembling matters: individual seeds vary by up to
   about 4 MAE on test.

**Model selection.** All tuning uses the validation split only, with 3 seeds per
configuration. The test set is used once, for the final numbers below.

**Baselines.**
- *Previous Season*: last season's points.
- *3-Season Average*: mean of the three input seasons.
- *FantasyPros*: preseason consensus projection (`points_half`). Players are matched on
  normalized name + season (case, punctuation and Jr./II-style suffixes stripped, plus a small
  alias table such as *Hollywood Brown → Marquise Brown* or *Kenny → Kenneth Gainwell*).
  When a name appears at more than one position, the projection at the player's own position
  wins. The team column is not used because it reflects each player's current team rather
  than their team that season. Coverage of test sequences is 87% for WR, 95% for TE and 92%
  for RB. The unmatched rows are mostly fringe players FantasyPros did not project, so the
  head-to-head is reported on the matched subset.

## Results

### Test set 2022–2024

Final run: `python -m fantasy_wr --params configs/best_params.json` (5-seed ensemble, refit on
train + validation).

**All test sequences (MAE):**

| Pos | n | Transformer | Previous Season | 3-Season Avg | Transformer R² |
|---|---|---|---|---|---|
| WR | 334 | **32.96** | 37.28 | 40.55 | 0.65 |
| TE | 189 | **22.87** | 24.97 | 25.54 | 0.64 |
| RB | 225 | **39.69** | 42.49 | 43.33 | 0.54 |

**Players FantasyPros projected:**

| Pos | n | Transformer MAE | FantasyPros MAE | Transformer Spearman | FantasyPros Spearman |
|---|---|---|---|---|---|
| WR | 290 | 35.36 | **32.17** | 0.78 | **0.84** |
| TE | 179 | 23.02 | **20.39** | 0.81 | **0.86** |
| RB | 208 | 40.61 | **30.49** | 0.75 | **0.87** |

**Individual ensemble members** (test MAE, mean ± std): WR 33.44 ± 0.75, TE 23.18 ± 0.48,
RB 40.33 ± 1.50.

**Shared vs. separate models** (development comparison: same hyperparameters, seeds and test
examples):

| Pos | Shared MAE | Separate per-position MAE |
|---|---|---|
| WR | **32.96** | 33.49 |
| TE | **22.87** | 23.52 |
| RB | 39.69 | **38.96** |

The gaps are within seed-to-seed spread. The shared model was kept: its members are more
consistent across seeds, and it is one model instead of three.

**Takeaways**
- **The Transformer beats both history baselines at every position.**
- **Best WR result so far:** 32.96 test MAE, vs. 33.42 for the earlier WR-only model. The gain
  comes mostly from low scorers (0–50 pt tier: 24.4 vs. 28.9). Elite WRs are slightly worse
  (200+ tier, n = 21: 77 vs. 61).
- **FantasyPros still leads at all three positions.** The gap is smallest for WR and TE (about
  3 MAE) and largest for RB (about 10). RB value depends heavily on role and workload context,
  such as depth-chart changes, free-agent signings and rookies, that historical stats can't
  see. Elite RBs are the weakest spot (200+ tier MAE of about 107 vs. 47 for FantasyPros).
- `configs/best_params.json` was tuned for the earlier WR-only model. Re-tuning on all three
  positions (`python -m fantasy_wr.tune search`) may improve results.

### Earlier WR-only experiments

These were run before the multi-position change, with 26 features and WRs only.

**Target/loss ablation** (validation, default hyperparameters, 5 seeds):

| Variant | Val MAE per seed | Val MAE, ensemble | Val MAE, 200+ pt players | Max prediction |
|---|---|---|---|---|
| Raw target, MSE (original) | 36.50 ± 0.53 | 35.39 | 70.0 | 192 |
| Standardized, MSE | 37.32 ± 0.17 | 36.44 | 64.3 | 210 |
| Standardized, Huber | 37.09 ± 0.35 | 36.34 | 64.3 | 206 |
| Residual, MSE | 37.37 ± 0.68 | 36.47 | 61.9 | 277 |
| **Residual, Huber** | 36.65 ± 0.47 | 35.43 | 63.8 | 278 |

Overall MAE is within seed noise across variants. The residual target removes the ~190-point
prediction ceiling.

**Hyperparameter search** (30 configurations × 3 seeds): the best configuration
(`configs/best_params.json`: d_model 32 · 4 heads · 2 layers · FF 64 · dropout 0.3 · residual +
Huber δ 0.5 · lr 3e-3) scored 36.14 ± 0.28 validation MAE vs. 36.68 ± 0.52 for the defaults.

**WR test MAE progression** (all 334 test sequences):

| Model | Test MAE |
|---|---|
| Original notebook setup (single seed, raw target) | 36.0 |
| Ridge regression on flattened features (reference) | 34.7 |
| Default config, residual + Huber, 5-seed ensemble | 34.9 |
| Tuned, WR-only, 5-seed ensemble | 33.4 |
| **Tuned, shared WR/TE/RB model, 5-seed ensemble** | **33.0** |
