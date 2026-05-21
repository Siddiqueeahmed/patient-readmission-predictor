"""
Pipeline CLI — run individual stages or the full sequence.

Usage:
    python -m src.cli ingest
    python -m src.cli features
    python -m src.cli train
    python -m src.cli evaluate
    python -m src.cli explain
    python -m src.cli all          # runs all stages in order
"""

from __future__ import annotations

import time
from pathlib import Path

import typer

app = typer.Typer(help="30-day readmission risk prediction pipeline")


def _banner(stage: str) -> None:
    typer.echo(f"\n{'='*60}")
    typer.echo(f"  STAGE: {stage.upper()}")
    typer.echo(f"{'='*60}")


@app.command()
def ingest() -> None:
    """Load raw data from configured source and write to data/processed/raw.parquet."""
    _banner("ingest")
    from src.data.loader import load_raw
    from src import config as cfg

    t0 = time.perf_counter()
    df = load_raw()
    out = Path(cfg.get("paths.raw_data", "data/processed/raw.parquet"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    elapsed = time.perf_counter() - t0
    typer.echo(f"  Rows: {len(df):,}  |  Positive rate: {df['readmitted_30d'].mean():.3f}")
    typer.echo(f"  Wrote: {out}  ({elapsed:.1f}s)")


@app.command()
def features() -> None:
    """Engineer features from raw.parquet and write features.parquet."""
    _banner("features")
    import polars as pl
    from src.features.engineer import add_features
    from src import config as cfg

    t0 = time.perf_counter()
    raw_path = Path(cfg.get("paths.raw_data", "data/processed/raw.parquet"))
    df = pl.read_parquet(raw_path)
    df_feat = add_features(df)
    out = Path(cfg.get("paths.features", "data/processed/features.parquet"))
    df_feat.write_parquet(out)
    elapsed = time.perf_counter() - t0
    typer.echo(f"  Features: {len(df_feat.columns)} columns  |  Rows: {len(df_feat):,}")
    typer.echo(f"  Wrote: {out}  ({elapsed:.1f}s)")


@app.command()
def train() -> None:
    """Train Logistic Regression baseline + XGBoost, calibrate, log to MLflow."""
    _banner("train")
    from src.models.train import run_training
    from src import config as cfg

    results = run_training(cfg.load_config())
    typer.echo(f"  LR  ROC-AUC: {results['lr_roc_auc']:.4f}  PR-AUC: {results['lr_pr_auc']:.4f}")
    typer.echo(f"  XGB ROC-AUC: {results['xgb_roc_auc']:.4f}  PR-AUC: {results['xgb_pr_auc']:.4f}")
    typer.echo(f"  Best model (by PR-AUC): {results['best_model']}")


@app.command()
def evaluate() -> None:
    """Evaluate best model on held-out test set; write reports/metrics.json and plots."""
    _banner("evaluate")
    from src.models.evaluate import run_evaluation
    from src import config as cfg
    import json

    metrics = run_evaluation(cfg.load_config())
    typer.echo(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    typer.echo(f"  PR-AUC    : {metrics['pr_auc']:.4f}")
    typer.echo(f"  Brier     : {metrics['brier_score']:.4f}")
    typer.echo(f"  Threshold : {metrics['optimal_threshold']:.3f}")
    typer.echo(f"  Recall@T  : {metrics['recall_at_optimal']:.3f}")
    typer.echo(f"  Precision@T: {metrics['precision_at_optimal']:.3f}")


@app.command()
def explain() -> None:
    """Compute SHAP global feature importance and sample local explanations."""
    _banner("explain")
    from src.models.explain import run_explain
    from src import config as cfg

    run_explain(cfg.load_config())
    typer.echo("  Saved SHAP plots to reports/")


@app.command()
def all() -> None:
    """Run the full pipeline: ingest → features → train → evaluate → explain."""
    _banner("ALL STAGES")
    stages = [
        ("ingest", ingest),
        ("features", features),
        ("train", train),
        ("evaluate", evaluate),
        ("explain", explain),
    ]
    for name, fn in stages:
        try:
            fn()
        except Exception as exc:
            typer.echo(f"\n  ERROR in stage '{name}': {exc}", err=True)
            raise typer.Exit(code=1)
    typer.echo("\n  Pipeline complete.")


if __name__ == "__main__":
    app()
