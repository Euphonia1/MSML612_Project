"""Model selection on the validation split only — the test split is never touched here.

    python -m fantasy_wr.tune ablation                      # target/loss ablation (old vs new objective)
    python -m fantasy_wr.tune search --trials 30            # random hyperparameter search -> best_params.json

The shared WR/TE/RB model is tuned and scored by validation MAE over all positions combined.

Every configuration is trained with several seeds and scored by mean validation MAE,
because with ~285 validation sequences a single seed is too noisy to rank configs.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, POSITIONS, STATS_CSV, TrainConfig
from .data import SequenceData, build_sequences, load_stats, split_by_year
from .evaluate import regression_metrics
from .train import fit_transformer, get_device

SEARCH_SPACE: dict[str, list] = {
    "d_model": [32, 64, 128],
    "nhead": [2, 4],
    "num_layers": [1, 2, 3],
    "dim_feedforward": [64, 128, 256],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "target_mode": ["standardized", "residual"],
    "loss": ["huber", "mse"],
    "huber_delta": [0.5, 1.0, 2.0],
    "batch_size": [32, 64],
    "lr": [3e-4, 1e-3, 3e-3],
    "weight_decay": [1e-4, 1e-3, 1e-2],
}

ABLATION: list[tuple[str, dict]] = [
    ("Raw target, MSE (original)", {"target_mode": "raw", "loss": "mse"}),
    ("Standardized target, MSE", {"target_mode": "standardized", "loss": "mse"}),
    ("Standardized target, Huber", {"target_mode": "standardized", "loss": "huber"}),
    ("Residual target, MSE", {"target_mode": "residual", "loss": "mse"}),
    ("Residual target, Huber", {"target_mode": "residual", "loss": "huber"}),
]

TUNABLE_KEYS = list(SEARCH_SPACE)


def evaluate_config(
    cfg: TrainConfig, train: SequenceData, val: SequenceData, seeds: list[int], device
) -> dict:
    """Train one model per seed on ``train`` (early-stopped on ``val``) and summarize."""
    maes, epochs, member_preds = [], [], []
    for seed in seeds:
        fm = fit_transformer(train, val, cfg, seed, device)
        pred = fm.predict(val)
        member_preds.append(pred)
        maes.append(regression_metrics(val.y, pred)["MAE"])
        epochs.append(fm.history.best_epoch)
    ens = np.mean(member_preds, axis=0)
    ens_metrics = regression_metrics(val.y, ens)
    elite = val.y >= 200
    per_pos = {
        f"val_mae_{p}_ensemble": float(np.mean(np.abs(ens[val.meta["Pos"].to_numpy() == p]
                                                      - val.y[val.meta["Pos"].to_numpy() == p])))
        for p in sorted(val.meta["Pos"].unique())
    }
    return {
        "val_mae_mean": float(np.mean(maes)),
        "val_mae_std": float(np.std(maes)),
        "val_mae_ensemble": ens_metrics["MAE"],
        "val_rmse_ensemble": ens_metrics["RMSE"],
        "val_spearman_ensemble": ens_metrics["Spearman"],
        "val_mae_200plus_ensemble": float(np.mean(np.abs(ens[elite] - val.y[elite]))) if elite.any() else np.nan,
        "pred_max": float(ens.max()),
        "best_epoch_mean": float(np.mean(epochs)),
        **per_pos,
    }


def sample_config(rng: np.random.Generator, base: TrainConfig) -> TrainConfig:
    while True:
        params = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        if params["d_model"] % params["nhead"] == 0:
            return replace(base, **params)


def run_ablation(train, val, base: TrainConfig, seeds, device, out: Path) -> pd.DataFrame:
    rows = []
    for name, overrides in ABLATION:
        t0 = time.time()
        res = evaluate_config(replace(base, **overrides), train, val, seeds, device)
        rows.append({"Variant": name, **res})
        print(f"{name:30s} val MAE {res['val_mae_mean']:.2f} ± {res['val_mae_std']:.2f} "
              f"(ensemble {res['val_mae_ensemble']:.2f}, 200+ {res['val_mae_200plus_ensemble']:.1f}, "
              f"max pred {res['pred_max']:.0f})  [{time.time() - t0:.0f}s]")
    table = pd.DataFrame(rows).set_index("Variant")
    table.to_csv(out / "ablation_target_loss.csv")
    return table


def run_search(train, val, base: TrainConfig, seeds, device, out: Path, trials: int, rng_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    candidates = [base] + [sample_config(rng, base) for _ in range(trials - 1)]
    rows = []
    for i, cfg in enumerate(candidates):
        t0 = time.time()
        res = evaluate_config(cfg, train, val, seeds, device)
        rows.append({"trial": i, **{k: getattr(cfg, k) for k in TUNABLE_KEYS}, **res})
        print(f"[{i + 1:3d}/{len(candidates)}] val MAE {res['val_mae_mean']:.2f} ± {res['val_mae_std']:.2f}  "
              f"{ {k: getattr(cfg, k) for k in TUNABLE_KEYS} }  [{time.time() - t0:.0f}s]")
        pd.DataFrame(rows).sort_values("val_mae_mean").to_csv(out / "search_trials.csv", index=False)

    table = pd.DataFrame(rows).sort_values("val_mae_mean").reset_index(drop=True)
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in table.iloc[0][TUNABLE_KEYS].items()}
    (out / "best_params.json").write_text(json.dumps(best, indent=2))
    print(f"\nBest (val MAE {table.iloc[0]['val_mae_mean']:.2f}): {best}")
    print(f"Saved to {out / 'best_params.json'} — use with: python -m fantasy_wr --params {out / 'best_params.json'}")
    return table


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["ablation", "search"])
    p.add_argument("--trials", type=int, default=30, help="search: number of configs (first is the default config)")
    p.add_argument("--seeds", type=int, default=3, help="seeds per config")
    p.add_argument("--rng-seed", type=int, default=0, help="search: sampling seed")
    p.add_argument("--stats", type=Path, default=STATS_CSV)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "tuning")
    p.add_argument("--device", default="auto")
    p.add_argument("--positions", nargs="+", default=list(POSITIONS), choices=list(POSITIONS))
    args = p.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts = split_by_year(build_sequences(load_stats(args.stats), positions=tuple(args.positions)))
    base = TrainConfig()
    print(f"Positions: {args.positions} | train {len(parts['train'])} / val {len(parts['val'])} sequences")
    seeds = [base.seed + i for i in range(args.seeds)]
    device = get_device(args.device)
    print(f"Device: {device} | seeds per config: {seeds}")
    (args.output_dir / "base_config.json").write_text(json.dumps(asdict(base), indent=2))

    if args.mode == "ablation":
        run_ablation(parts["train"], parts["val"], base, seeds, device, args.output_dir)
    else:
        run_search(parts["train"], parts["val"], base, seeds, device, args.output_dir, args.trials, args.rng_seed)


if __name__ == "__main__":
    main()
