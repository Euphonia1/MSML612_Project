"""End-to-end pipeline: build data, train the Transformer, compare against baselines.

Usage:
    python -m fantasy_wr                 # full run, outputs to ./outputs
    python -m fantasy_wr --epochs 5      # quick smoke run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from .baselines import BASELINES
from .config import FEATURES, OUTPUT_DIR, PROJECTIONS_CSV, STATS_CSV, SplitConfig, TrainConfig
from .data import SequenceData, SequenceScaler, build_sequences, load_stats, make_loader, split_by_year
from .evaluate import compare_by_season, compare_models, error_by_range
from .model import FantasyTransformer
from .plots import plot_actual_vs_predicted, plot_learning_curves, plot_mae_by_range
from .projections import attach_projections, load_fantasypros
from .train import get_device, predict, set_seed, train_model

HISTORY_MODELS = ["Transformer", "3-Season Average", "Previous Season"]
H2H_MODELS = ["Transformer", "FantasyPros", "3-Season Average", "Previous Season"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = TrainConfig()
    p = argparse.ArgumentParser(description="Predict next-season WR half-PPR points with a Transformer.")
    p.add_argument("--stats", type=Path, default=STATS_CSV, help="historical stats CSV")
    p.add_argument("--projections", type=Path, default=PROJECTIONS_CSV, help="FantasyPros projections CSV")
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--quiet", action="store_true", help="suppress per-epoch logging")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args(argv)


def _prediction_frame(part: SequenceData, transformer_preds) -> pd.DataFrame:
    df = part.meta.copy()
    df["Actual"] = part.y
    df["Transformer"] = transformer_preds
    for name, fn in BASELINES.items():
        df[name] = fn(part.X)
    return df


def _show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.round(3).to_string())


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    cfg = TrainConfig(
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, lr=args.lr, seed=args.seed
    )
    splits = SplitConfig()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = get_device(args.device)
    print(f"Device: {device}")

    # ---- Data ---------------------------------------------------------------
    data = build_sequences(load_stats(args.stats), year_range=(splits.min_year, splits.max_year))
    parts = split_by_year(data, splits)
    for name, part in parts.items():
        print(f"{name:>5}: {len(part):5d} sequences  X={part.X.shape}")

    scaler = SequenceScaler().fit(parts["train"].X)
    loaders = {
        name: make_loader(scaler.transform(part.X), part.y, cfg.batch_size, shuffle=(name == "train"))
        for name, part in parts.items()
    }

    # ---- Train --------------------------------------------------------------
    model = FantasyTransformer(
        input_dim=len(FEATURES),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
    ).to(device)
    history = train_model(model, loaders["train"], loaders["val"], cfg, device, verbose=not args.quiet)
    print(f"Best validation MSE {history.best_val_loss:.2f} at epoch {history.best_epoch}")

    torch.save(
        {
            "model_state": model.state_dict(),
            "train_config": asdict(cfg),
            "features": FEATURES,
            "scaler": {k: v.tolist() for k, v in scaler.state_dict().items()},
        },
        out / "model.pt",
    )
    pd.DataFrame(
        {
            "epoch": range(1, len(history.train_loss) + 1),
            "train_mse": history.train_loss,
            "val_mse": history.val_loss,
            "train_mae": history.train_mae,
            "val_mae": history.val_mae,
        }
    ).to_csv(out / "history.csv", index=False)

    # ---- Predict ------------------------------------------------------------
    val_df = _prediction_frame(parts["val"], predict(model, loaders["val"], device))
    test_df = _prediction_frame(parts["test"], predict(model, loaders["test"], device))
    test_df["FantasyPros"] = attach_projections(test_df, load_fantasypros(args.projections))
    matched = test_df[test_df["FantasyPros"].notna()]

    # ---- Evaluate -----------------------------------------------------------
    results = {
        "metrics_val": compare_models(val_df["Actual"], {m: val_df[m] for m in HISTORY_MODELS}),
        "metrics_test_all": compare_models(test_df["Actual"], {m: test_df[m] for m in HISTORY_MODELS}),
        "metrics_test_vs_fantasypros": compare_models(matched["Actual"], {m: matched[m] for m in H2H_MODELS}),
        "mae_by_season_vs_fantasypros": compare_by_season(matched, H2H_MODELS),
        "mae_by_range_vs_fantasypros": error_by_range(matched, H2H_MODELS),
    }

    _show(f"Validation {splits.val[0]}–{splits.val[1]} (all sequences)", results["metrics_val"])
    _show(f"Test {splits.test[0]}–{splits.test[1]} (all sequences)", results["metrics_test_all"])
    print(
        f"\nFantasyPros coverage: {len(matched)}/{len(test_df)} test sequences "
        f"({len(matched) / len(test_df):.0%}) have a preseason projection."
    )
    _show("Test vs FantasyPros (matched players)", results["metrics_test_vs_fantasypros"])
    _show("MAE by season (matched players)", results["mae_by_season_vs_fantasypros"])
    _show("MAE by scoring tier (matched players)", results["mae_by_range_vs_fantasypros"])

    for name, df in results.items():
        df.to_csv(out / f"{name}.csv")
    val_df.to_csv(out / "predictions_val.csv", index=False)
    test_df.assign(
        Transformer_Abs_Error=(test_df["Transformer"] - test_df["Actual"]).abs(),
        FantasyPros_Abs_Error=(test_df["FantasyPros"] - test_df["Actual"]).abs(),
    ).to_csv(out / "predictions_test.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "best_epoch": history.best_epoch,
                "best_val_mse": history.best_val_loss,
                "n_sequences": {k: len(v) for k, v in parts.items()},
                "fantasypros_matched": int(len(matched)),
                "metrics_test_vs_fantasypros": results["metrics_test_vs_fantasypros"].to_dict(orient="index"),
            },
            indent=2,
        )
    )

    if not args.no_plots:
        plot_learning_curves(history, out / "learning_curves.png")
        plot_actual_vs_predicted(
            matched, ["Transformer", "FantasyPros"], out / "actual_vs_predicted_test.png",
            f"Actual vs predicted, test {splits.test[0]}–{splits.test[1]} (players FantasyPros projected)",
        )
        plot_mae_by_range(
            results["mae_by_range_vs_fantasypros"], H2H_MODELS, out / "mae_by_range_test.png",
            "Test MAE by actual scoring tier",
        )

    print(f"\nOutputs written to {out}")
    return results


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
