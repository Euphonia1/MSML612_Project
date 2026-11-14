"""End-to-end pipeline: build WR/TE/RB data, train the shared Transformer ensemble, and
compare it with history baselines and FantasyPros for every position.

Protocol
    1. Train ``n_seeds`` members on train, early-stopped on validation -> validation metrics.
    2. (refit) Retrain ``n_seeds`` members on train+val for the median best epoch.
    3. Average member predictions on the test set.

Usage:
    python -m fantasy_wr --params configs/best_params.json
    python -m fantasy_wr --positions WR TE
    python -m fantasy_wr --seeds 1 --epochs 5 --quiet          # quick smoke run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import BASELINES
from .config import OUTPUT_DIR, POSITIONS, PROJECTIONS_CSV, STATS_CSV, SplitConfig, TrainConfig
from .data import SequenceData, build_sequences, load_stats, split_by_year
from .evaluate import compare_by_season, compare_models, error_by_range, regression_metrics
from .plots import plot_actual_vs_predicted, plot_learning_curves, plot_mae_by_range
from .projections import attach_projections, load_fantasypros
from .train import FittedModel, fit_transformer, get_device

MODEL = "Transformer"
HISTORY_MODELS = [MODEL, "3-Season Average", "Previous Season"]
H2H_MODELS = [MODEL, "FantasyPros", "3-Season Average", "Previous Season"]

# CLI flags that override TrainConfig fields when given
_OVERRIDES = {
    "epochs": int, "patience": int, "batch_size": int, "lr": float, "seed": int,
    "target_mode": str, "loss": str,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Predict next-season half-PPR points for WR/TE/RB with a shared Transformer ensemble.",
        epilog="Unset hyperparameter flags fall back to --params, then to config.TrainConfig.",
    )
    p.add_argument("--stats", type=Path, default=STATS_CSV, help="historical stats CSV")
    p.add_argument("--projections", type=Path, default=PROJECTIONS_CSV, help="FantasyPros projections CSV")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--params", type=Path, help="JSON of TrainConfig overrides (e.g. from fantasy_wr.tune)")
    p.add_argument("--positions", nargs="+", default=list(POSITIONS), choices=list(POSITIONS))
    p.add_argument("--device", default="auto", help="auto (cuda, else cpu) | cpu | cuda | mps")
    p.add_argument("--seeds", type=int, dest="n_seeds", help="ensemble size")
    p.add_argument("--no-refit", dest="refit", action="store_false", default=None,
                   help="test with the train-only models instead of refitting on train+val")
    for name, typ in _OVERRIDES.items():
        p.add_argument(f"--{name.replace('_', '-')}", type=typ, dest=name)
    p.add_argument("--quiet", action="store_true", help="suppress per-epoch logging")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> TrainConfig:
    cfg = TrainConfig()
    if args.params:
        params = json.loads(Path(args.params).read_text())
        valid = {f.name for f in fields(TrainConfig)}
        unknown = set(params) - valid
        if unknown:
            raise ValueError(f"Unknown TrainConfig keys in {args.params}: {sorted(unknown)}")
        cfg = replace(cfg, **params)
    cli = {k: getattr(args, k) for k in [*_OVERRIDES, "n_seeds", "refit"] if getattr(args, k) is not None}
    return replace(cfg, **cli)


def fit_members(
    train: SequenceData, val: SequenceData | None, cfg: TrainConfig, device, verbose: bool,
    max_epochs: int | None = None,
) -> list[FittedModel]:
    members = []
    for i in range(cfg.n_seeds):
        fm = fit_transformer(train, val, cfg, cfg.seed + i, device, max_epochs=max_epochs, verbose=verbose)
        if val is not None:
            print(f"  seed {fm.seed}: best epoch {fm.history.best_epoch:3d}, val MAE {fm.history.best_score:.2f}")
        members.append(fm)
    return members


def _base_frame(part: SequenceData) -> pd.DataFrame:
    df = part.meta.copy()
    df["Actual"] = part.y
    for name, fn in BASELINES.items():
        df[name] = fn(part.X)
    return df


def _per_position(df: pd.DataFrame, positions: list[str], fn) -> pd.DataFrame:
    """Apply ``fn(sub_df)`` per position and stack the results with a ``Pos`` index level."""
    return pd.concat({p: fn(df[df["Pos"] == p]) for p in positions}, names=["Pos"])


def _show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.round(2).to_string())


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    cfg = build_config(args)
    positions = list(args.positions)
    splits = SplitConfig()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"Device: {device} | positions: {positions}")
    print(f"Config: {asdict(cfg)}")

    # ---- Data ---------------------------------------------------------------
    parts = split_by_year(
        build_sequences(load_stats(args.stats), positions=tuple(positions),
                        year_range=(splits.min_year, splits.max_year))
    )
    for name, part in parts.items():
        print(f"{name:>5}: {len(part):5d} sequences  {part.meta['Pos'].value_counts().to_dict()}")
    train, val, test = parts["train"], parts["val"], parts["test"]

    # ---- 1. Train on train, early-stop on val --------------------------------
    print(f"\nTraining {cfg.n_seeds} model(s) on train, early stopping on validation")
    val_members = fit_members(train, val, cfg, device, verbose=not args.quiet)

    # ---- 2. Refit on train+val for the median best epoch ---------------------
    if cfg.refit:
        refit_epochs = int(np.median([m.history.best_epoch for m in val_members]))
        print(f"Refitting {cfg.n_seeds} model(s) on train+val for {refit_epochs} epochs")
        test_members = fit_members(SequenceData.concat(train, val), None, cfg, device,
                                   verbose=False, max_epochs=refit_epochs)
    else:
        refit_epochs = None
        test_members = val_members

    # ---- Predict ------------------------------------------------------------
    val_df, test_df = _base_frame(val), _base_frame(test)
    val_df[MODEL] = np.mean([m.predict(val) for m in val_members], axis=0)
    member_preds = [m.predict(test) for m in test_members]
    test_df[MODEL] = np.mean(member_preds, axis=0)
    test_df[f"{MODEL}_Std"] = np.std(member_preds, axis=0)
    test_df["FantasyPros"] = attach_projections(test_df, load_fantasypros(args.projections))
    matched = test_df[test_df["FantasyPros"].notna()]

    torch.save(
        {"train_config": asdict(cfg), "positions": positions, "refit_epochs": refit_epochs,
         "members": [m.state_dict() for m in test_members]},
        out / "model.pt",
    )
    pd.concat([
        pd.DataFrame({
            "seed": m.seed, "epoch": range(1, len(m.history.train_mae) + 1), "lr": m.history.lr,
            "train_mse": m.history.train_mse, "val_mse": m.history.val_mse,
            "train_mae": m.history.train_mae, "val_mae": m.history.val_mae,
        })
        for m in val_members
    ]).to_csv(out / "history.csv", index=False)

    # ---- Evaluate -----------------------------------------------------------
    member_rows = [
        {"Pos": p, "Seed": m.seed, **regression_metrics(test.y[mask], pred[mask])}
        for m, pred in zip(test_members, member_preds)
        for p in positions
        for mask in [(test.meta["Pos"] == p).to_numpy()]
    ]
    results = {
        "metrics_val": _per_position(val_df, positions, lambda d: compare_models(d["Actual"], {m: d[m] for m in HISTORY_MODELS})),
        "metrics_test_all": _per_position(test_df, positions, lambda d: compare_models(d["Actual"], {m: d[m] for m in HISTORY_MODELS})),
        "metrics_test_vs_fantasypros": _per_position(
            matched, positions, lambda d: compare_models(d["Actual"], {m: d[m] for m in H2H_MODELS})
        ),
        "mae_by_season_vs_fantasypros": _per_position(matched, positions, lambda d: compare_by_season(d, H2H_MODELS)),
        "mae_by_range_vs_fantasypros": _per_position(matched, positions, lambda d: error_by_range(d, H2H_MODELS)),
        "members_test": pd.DataFrame(member_rows).set_index(["Pos", "Seed"]),
    }

    metric_cols = ["N", "MAE", "RMSE", "Bias", "R2", "Spearman"]
    _show(f"Validation {splits.val[0]}–{splits.val[1]}", results["metrics_val"][metric_cols])
    _show(f"Test {splits.test[0]}–{splits.test[1]}, all sequences", results["metrics_test_all"][metric_cols])
    coverage = matched.groupby("Pos").size().reindex(positions) / test_df.groupby("Pos").size().reindex(positions)
    print("\nFantasyPros coverage of test sequences: " + ", ".join(f"{p} {coverage[p]:.0%}" for p in positions))
    _show("Test vs FantasyPros (players FantasyPros projected)", results["metrics_test_vs_fantasypros"][metric_cols])
    _show("Test MAE by season (FantasyPros-matched)", results["mae_by_season_vs_fantasypros"])
    _show("Test MAE by scoring tier (FantasyPros-matched)", results["mae_by_range_vs_fantasypros"])
    if cfg.n_seeds > 1:
        _show("Individual ensemble members, test MAE",
              results["members_test"].groupby("Pos")["MAE"].agg(["mean", "std", "min", "max"]))

    for name, df in results.items():
        df.to_csv(out / f"{name}.csv")
    val_df.to_csv(out / "predictions_val.csv", index=False)
    test_df.to_csv(out / "predictions_test.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "device": str(device),
        "positions": positions,
        "train_config": asdict(cfg),
        "n_sequences": {k: v.meta["Pos"].value_counts().to_dict() for k, v in parts.items()},
        "val_best_epochs": [m.history.best_epoch for m in val_members],
        "refit_epochs": refit_epochs,
        "fantasypros_coverage": coverage.round(3).to_dict(),
        "test_mae_vs_fantasypros": results["metrics_test_vs_fantasypros"]["MAE"].unstack().round(3).to_dict(orient="index"),
    }, indent=2))

    if not args.no_plots:
        plot_learning_curves([m.history for m in val_members], out / "learning_curves.png")
        plot_actual_vs_predicted(
            matched, positions, [MODEL, "FantasyPros"], out / "actual_vs_predicted_test.png",
            f"Actual vs predicted, test {splits.test[0]}–{splits.test[1]} (players FantasyPros projected)",
        )
        plot_mae_by_range(
            results["mae_by_range_vs_fantasypros"], positions, H2H_MODELS, out / "mae_by_range_test.png",
            "Test MAE by actual scoring tier (players FantasyPros projected)",
        )

    print(f"\nOutputs written to {out}")
    return results


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
