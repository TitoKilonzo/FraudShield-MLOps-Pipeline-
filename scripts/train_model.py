#!/usr/bin/env python3
"""
train_model.py — End-to-end training pipeline

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --algorithm random_forest
    python scripts/train_model.py --samples 100000 --algorithm xgboost
"""
import sys
import logging
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument("--algorithm", default="xgboost", choices=["xgboost", "random_forest"])
    parser.add_argument("--samples", type=int, default=50000, help="Training dataset size")
    parser.add_argument("--fraud-ratio", type=float, default=0.015, help="Fraud rate in dataset")
    args = parser.parse_args()

    console.print(Panel.fit(
        f"[bold cyan]🛡️  FraudShield MLOps — Training Pipeline[/bold cyan]\n"
        f"Algorithm: [yellow]{args.algorithm}[/yellow]  |  "
        f"Samples: [yellow]{args.samples:,}[/yellow]  |  "
        f"Fraud rate: [yellow]{args.fraud_ratio:.1%}[/yellow]",
        border_style="cyan"
    ))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:

        # Step 1: Generate data
        task = progress.add_task("[cyan]Generating synthetic transaction data...", total=None)
        from src.data.data_generator import TransactionDataGenerator
        gen = TransactionDataGenerator()
        df = gen.generate_batch(n_samples=args.samples, fraud_ratio=args.fraud_ratio)
        Path("data").mkdir(exist_ok=True)
        df.to_csv("data/transactions.csv", index=False)
        progress.update(task, description=f"[green]✓ Generated {len(df):,} transactions")
        progress.stop_task(task)

        fraud_count = int(df["is_fraud"].sum())
        console.print(f"  [dim]Fraud: {fraud_count:,} ({fraud_count/len(df)*100:.2f}%) | Legit: {len(df)-fraud_count:,}[/dim]")

        # Step 2: Build features
        task = progress.add_task("[cyan]Engineering features (sliding windows)...", total=None)
        from src.features.feature_engine import BatchFeatureBuilder
        builder = BatchFeatureBuilder()
        features_df = builder.build(df)
        features_df.to_csv("data/features.csv", index=False)
        progress.update(task, description=f"[green]✓ Features computed: {features_df.shape[1]} columns")
        progress.stop_task(task)

        # Step 3: Train model
        task = progress.add_task(f"[cyan]Training {args.algorithm} model with MLflow...", total=None)
        from src.models.trainer import FraudModelTrainer
        trainer = FraudModelTrainer()
        result = trainer.train(features_df, algorithm=args.algorithm)
        progress.update(task, description="[green]✓ Model trained & logged to MLflow")
        progress.stop_task(task)

    # Results summary
    metrics = result["metrics"]
    console.print()
    console.print(Panel(
        f"[bold green]✅ Training Complete![/bold green]\n\n"
        f"[bold]Algorithm:[/bold]      {result['algorithm'].upper()}\n"
        f"[bold]MLflow Run:[/bold]     {result['run_id'][:16]}...\n"
        f"[bold]Model Path:[/bold]     {result['model_path']}\n\n"
        f"[bold cyan]── Performance Metrics ──────────────────[/bold cyan]\n"
        f"ROC-AUC:           [yellow]{metrics.get('roc_auc', 0):.4f}[/yellow]\n"
        f"Avg Precision:     [yellow]{metrics.get('avg_precision', 0):.4f}[/yellow]\n"
        f"Optimal F1:        [yellow]{metrics.get('optimal_f1', 0):.4f}[/yellow]\n"
        f"Precision:         [yellow]{metrics.get('optimal_precision', 0):.4f}[/yellow]\n"
        f"Recall:            [yellow]{metrics.get('optimal_recall', 0):.4f}[/yellow]\n"
        f"False Pos Rate:    [yellow]{metrics.get('optimal_fpr', 0):.4f}[/yellow]\n"
        f"Inference Latency: [yellow]{metrics.get('avg_inference_latency_ms', 0):.2f} ms[/yellow]\n\n"
        f"[bold cyan]── Optimal Threshold ───────────────────[/bold cyan]\n"
        f"Threshold:         [yellow]{metrics.get('optimal_threshold', 0.5):.4f}[/yellow]\n\n"
        f"[dim]View experiments: mlflow ui --port 5000[/dim]",
        border_style="green",
        title="Training Results"
    ))

    console.print("\n[bold]Next steps:[/bold]")
    console.print("  1. [cyan]python scripts/run_demo.py[/cyan]      — Run live stream demo")
    console.print("  2. [cyan]python -m uvicorn src.api.main:app --reload[/cyan]  — Start API server")
    console.print("  3. [cyan]mlflow ui[/cyan]                        — View MLflow dashboard")


if __name__ == "__main__":
    main()
