#!/usr/bin/env python3
"""
run_demo.py — End-to-end live fraud detection demo

Simulates a real-time transaction stream, scores each transaction,
and displays a live dashboard in the terminal.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --tps 20 --duration 60
"""
import sys
import asyncio
import time
import random
import argparse
import logging
from pathlib import Path
from datetime import datetime
from collections import deque

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.text import Text
from rich import box

logging.basicConfig(level=logging.WARNING)
console = Console()

# ── Demo State ────────────────────────────────────────────────────────────────
stats = {
    "processed": 0,
    "fraud": 0,
    "errors": 0,
    "latencies": deque(maxlen=200),
    "recent_alerts": deque(maxlen=10),
    "start_time": time.time(),
}


def build_dashboard(stats: dict, recent_txns: deque) -> Layout:
    """Build the live terminal dashboard layout."""
    import numpy as np

    elapsed = time.time() - stats["start_time"]
    tps = stats["processed"] / max(elapsed, 1)
    fraud_rate = stats["fraud"] / max(stats["processed"], 1)
    avg_lat = float(np.mean(stats["latencies"])) if stats["latencies"] else 0
    p95_lat = float(np.percentile(list(stats["latencies"]), 95)) if len(stats["latencies"]) > 10 else 0

    # Header
    header = Panel(
        f"[bold cyan]🛡️  FraudShield Live Demo[/bold cyan]  |  "
        f"[dim]{datetime.now().strftime('%H:%M:%S')}[/dim]  |  "
        f"Elapsed: [yellow]{elapsed:.0f}s[/yellow]",
        style="on black", box=box.HORIZONTALS
    )

    # Stats panel
    fraud_color = "red" if fraud_rate > 0.05 else "green"
    lat_color = "red" if avg_lat > 100 else "yellow" if avg_lat > 50 else "green"

    stats_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    stats_table.add_column("Metric", style="dim")
    stats_table.add_column("Value", justify="right")
    stats_table.add_row("Transactions Processed", f"[bold white]{stats['processed']:,}[/bold white]")
    stats_table.add_row("Fraud Detected", f"[bold red]{stats['fraud']:,}[/bold red]")
    stats_table.add_row("Fraud Rate", f"[{fraud_color}]{fraud_rate:.2%}[/{fraud_color}]")
    stats_table.add_row("Throughput", f"[bold yellow]{tps:.1f} TPS[/bold yellow]")
    stats_table.add_row("Avg Latency", f"[{lat_color}]{avg_lat:.1f} ms[/{lat_color}]")
    stats_table.add_row("P95 Latency", f"[{lat_color}]{p95_lat:.1f} ms[/{lat_color}]")
    stats_table.add_row("Errors", f"[red]{stats['errors']}[/red]")

    stats_panel = Panel(stats_table, title="[bold]📊 System Metrics[/bold]", border_style="cyan")

    # Recent transactions
    txn_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    txn_table.add_column("Time", width=8)
    txn_table.add_column("User", width=14)
    txn_table.add_column("Amount", justify="right", width=10)
    txn_table.add_column("Category", width=16)
    txn_table.add_column("Country", width=6)
    txn_table.add_column("Score", justify="right", width=8)
    txn_table.add_column("Risk", width=12)

    for txn in list(recent_txns)[-15:]:
        ts = txn.get("time", "")
        user = txn.get("user_id", "")[:12]
        amount = f"${txn.get('amount', 0):,.2f}"
        cat = txn.get("category", "")[:14]
        country = txn.get("country", "")
        score = txn.get("score", 0)
        tier = txn.get("tier", "MINIMAL")
        emoji = txn.get("emoji", "⚪")

        score_str = f"{score:.3f}"
        if tier in ("CRITICAL", "HIGH"):
            row_style = "bold red on dark_red"
        elif tier == "MEDIUM":
            row_style = "yellow"
        else:
            row_style = "dim"

        txn_table.add_row(ts, user, amount, cat, country, score_str, f"{emoji} {tier}", style=row_style)

    txn_panel = Panel(txn_table, title="[bold]💳 Live Transaction Stream[/bold]", border_style="blue")

    # Alerts panel
    alerts_text = Text()
    if stats["recent_alerts"]:
        for alert in list(stats["recent_alerts"])[-5:]:
            alerts_text.append(f"🚨 {alert}\n", style="bold red")
    else:
        alerts_text.append("No alerts — system nominal ✓", style="dim green")

    alerts_panel = Panel(alerts_text, title="[bold]🚨 Fraud Alerts[/bold]", border_style="red")

    layout = Layout()
    layout.split_column(
        Layout(header, size=3),
        Layout(name="main"),
    )
    layout["main"].split_row(
        Layout(stats_panel, ratio=1),
        Layout(name="right", ratio=3),
    )
    layout["right"].split_column(
        Layout(txn_panel, ratio=3),
        Layout(alerts_panel, ratio=1),
    )
    return layout


async def run_demo(tps: int = 10, duration: int = 60, fraud_ratio: float = 0.03):
    """Main demo loop."""
    console.print("[bold cyan]Loading FraudShield components...[/bold cyan]")

    import yaml
    config = yaml.safe_load(open("config/config.yaml"))

    from src.features.feature_engine import RealTimeFeatureEngine, get_redis_client
    from src.models.predictor import FraudPredictor
    from src.data.data_generator import TransactionDataGenerator

    redis = get_redis_client(config)
    feature_engine = RealTimeFeatureEngine(redis_client=redis, config=config)
    predictor = FraudPredictor(redis_client=redis, threshold=config["model"]["threshold"])

    if not predictor.model:
        console.print("[bold red]❌ No trained model found![/bold red]")
        console.print("[yellow]Run: python scripts/train_model.py[/yellow]")
        return

    gen = TransactionDataGenerator()
    interval = 1.0 / tps
    recent_txns: deque = deque(maxlen=20)

    console.print(f"[bold green]✅ Ready! Simulating {tps} TPS for {duration}s[/bold green]\n")
    await asyncio.sleep(0.5)

    with Live(build_dashboard(stats, recent_txns), refresh_per_second=4, console=console) as live:
        start = time.time()
        while (time.time() - start) < duration:
            t0 = time.perf_counter()

            is_fraud = random.random() < fraud_ratio
            txn = gen.generate_stream_transaction(is_fraud=is_fraud)

            try:
                features = feature_engine.compute_features(txn)
                features["transaction_id"] = txn.get("transaction_id", "")
                result = predictor.predict(features)
                feature_engine.record_transaction(txn)

                latency = result.get("latency_ms", 0)
                stats["latencies"].append(latency)
                stats["processed"] += 1

                if result.get("is_fraud", False):
                    stats["fraud"] += 1
                    msg = (
                        f"{txn['user_id']} | ${txn['amount']:,.2f} | "
                        f"{txn['merchant_category']} | {txn['country']} | "
                        f"p={result['fraud_probability']:.3f}"
                    )
                    stats["recent_alerts"].append(msg)

                recent_txns.append({
                    "time":     datetime.now().strftime("%H:%M:%S"),
                    "user_id":  txn["user_id"],
                    "amount":   txn["amount"],
                    "category": txn["merchant_category"],
                    "country":  txn["country"],
                    "score":    result.get("fraud_probability", 0),
                    "tier":     result.get("risk_tier", "MINIMAL"),
                    "emoji":    result.get("risk_emoji", "⚪"),
                })

            except Exception as e:
                stats["errors"] += 1

            live.update(build_dashboard(stats, recent_txns))

            # Rate limiting
            elapsed_iter = time.perf_counter() - t0
            sleep_time = max(0, interval - elapsed_iter)
            await asyncio.sleep(sleep_time)

    console.print(Panel(
        f"[bold green]Demo complete![/bold green]\n\n"
        f"Processed: [bold]{stats['processed']:,}[/bold] transactions\n"
        f"Fraud detected: [bold red]{stats['fraud']:,}[/bold red] "
        f"({stats['fraud']/max(stats['processed'],1):.2%})\n"
        f"Avg latency: [bold yellow]{sum(stats['latencies'])/max(len(stats['latencies']),1):.1f} ms[/bold yellow]\n"
        f"Throughput: [bold cyan]{stats['processed']/(time.time()-stats['start_time']):.1f} TPS[/bold cyan]",
        border_style="green",
        title="📊 Final Results"
    ))


def main():
    parser = argparse.ArgumentParser(description="FraudShield live demo")
    parser.add_argument("--tps", type=int, default=10, help="Transactions per second")
    parser.add_argument("--duration", type=int, default=60, help="Duration in seconds")
    parser.add_argument("--fraud-ratio", type=float, default=0.03, help="Fraud rate (0.0–1.0)")
    args = parser.parse_args()
    asyncio.run(run_demo(tps=args.tps, duration=args.duration, fraud_ratio=args.fraud_ratio))


if __name__ == "__main__":
    main()
