# Predicting WR Fantasy Points with a Transformer (MSML612)

A Transformer encoder that predicts an NFL wide receiver's **next-season half-PPR fantasy
points** from their previous three seasons of statistics. It is benchmarked against naive
history baselines and against **FantasyPros preseason projections**, an industry-standard
expert consensus.

## Project layout

```
├── data/
│   ├── fantasy_data.csv                       # player-season stats, 1970–2024 (Pro Football Reference)
│   └── fantasypros_projections_2022_2024.csv  # FantasyPros preseason projections (baseline)
├── notebooks/
│   └── FinalProject.ipynb                     # original exploratory Colab notebook (reference only)
├── src/fantasy_wr/
│   ├── config.py        # paths, feature list, chronological splits, hyperparameters
│   ├── data.py          # 3-season sliding windows, splits, scaling, DataLoaders
│   ├── projections.py   # FantasyPros loading + name matching to the stats data
│   ├── baselines.py     # previous-season and 3-season-average baselines
│   ├── model.py         # FantasyTransformer
│   ├── train.py         # training loop with early stopping, inference
│   ├── evaluate.py      # MAE / RMSE / bias / R² / Spearman, per-season & per-tier tables
│   ├── plots.py         # learning curves, actual-vs-predicted, MAE by tier
│   └── cli.py           # end-to-end pipeline (`python -m fantasy_wr`)
├── tests/               # pytest unit tests (synthetic data, ~2 s)
├── outputs/             # generated metrics, predictions, plots, model checkpoint (git-ignored)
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
python -m fantasy_wr                    # full run (≈1 min on Apple Silicon); results in outputs/
python -m fantasy_wr --epochs 5 --quiet # quick smoke run
python -m fantasy_wr --device cpu --seed 7 --output-dir outputs/seed7
pytest                                  # unit tests
```

Run `python -m fantasy_wr --help` for all options (learning rate, batch size, patience, data paths).

### Outputs

| File | Contents |
|---|---|
| `metrics_val.csv` | Transformer vs. history baselines on validation (2019–2021) |
| `metrics_test_all.csv` | Same, on every test sequence (2022–2024) |
| `metrics_test_vs_fantasypros.csv` | Head-to-head including FantasyPros, on test players FantasyPros projected |
| `mae_by_season_vs_fantasypros.csv` | MAE per model per target season |
| `mae_by_range_vs_fantasypros.csv` | MAE per model by actual scoring tier |
| `predictions_{val,test}.csv` | Per-player predictions from every model |
| `history.csv`, `learning_curves.png` | Training/validation curves |
| `actual_vs_predicted_test.png`, `mae_by_range_test.png` | Test-set comparison plots |
| `model.pt` | Best checkpoint + scaler parameters + feature list |
| `summary.json` | Run summary |

## Methodology

**Examples.** For every WR with ≥4 consecutive seasons (2000–2024), a sliding window takes three
consecutive seasons × 26 features (usage, receiving, rushing, per-game rates, VORP and
half-PPR points) as input; the target is half-PPR points in the following season. Windows
spanning a missed season are skipped.

**Splits.** These are chronological by target season, so there is no look-ahead:

| Split | Target seasons | Sequences |
|---|---|---|
| Train | 2003–2018 | 1,402 |
| Validation | 2019–2021 | 285 |
| Test | 2022–2024 | 334 |

Features are standardized with statistics fit on the training split only.

**Model.** Linear embedding (26→64), learned positional embedding over the 3 seasons, 2-layer
Transformer encoder (4 heads, FF 128, GELU, dropout 0.1), mean-pooling across seasons, MLP
regression head. MSE loss, AdamW (lr 1e-3, wd 1e-4), batch 32, early stopping on validation MSE
(patience 15).

**Baselines.**
- *Previous Season*: last season's points.
- *3-Season Average*: mean of the three input seasons.
- *FantasyPros*: preseason consensus projection (`points_half`). Players are matched on
  normalized name + season (case, punctuation and Jr./II-style suffixes stripped, plus a small
  alias table such as *Hollywood Brown → Marquise Brown*). The team column is not used because
  it reflects each player's current team rather than their team that season. 290 of 334 test
  sequences (87%) match. The unmatched rows are fringe players FantasyPros did not project, so
  the head-to-head is reported on the matched subset.

## Results (seed 42)

Test set, players FantasyPros projected (n = 290):

| Model | MAE | RMSE | Bias | R² | Spearman |
|---|---|---|---|---|---|
| **FantasyPros** | **32.2** | **43.5** | +12.8 | **0.66** | **0.84** |
| Transformer | 37.7 | 47.9 | **+2.8** | 0.59 | 0.74 |
| Previous Season | 40.3 | 53.5 | +16.0 | 0.49 | 0.76 |
| 3-Season Average | 43.1 | 52.7 | +20.5 | 0.50 | 0.75 |

On all 334 test sequences, the Transformer (MAE 36.0, R² 0.61) beats both history baselines
(37.3 / 40.6).

**Takeaways**
- The Transformer clearly beats naive history baselines on MAE, RMSE, R² and bias. It is
  roughly on par with FantasyPros in 2022 (38.1 vs 39.4) and 2024 (39.5 vs 37.4), but much
  worse in 2023 (35.8 vs 21.6).
- It is the most accurate model for the 50–100 point tier. However, its predictions top out
  near ~190 points, so it badly under-predicts elite WRs (200+ tier MAE 79 vs 41 for
  FantasyPros). This regression-to-the-mean is the main gap to close.
- FantasyPros ranks players much better (Spearman 0.84 vs 0.74). It also uses information the
  model can't see, such as off-season moves, depth charts, QB changes and injuries.

Numbers vary slightly by seed and device; re-run `python -m fantasy_wr` to regenerate.
