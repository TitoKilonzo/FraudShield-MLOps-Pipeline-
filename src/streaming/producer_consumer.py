"""
Transaction Stream Simulator
Simulates Kafka-style streaming using asyncio queues.
Set use_simulation: false in config.yaml to use real Kafka.
"""
import asyncio
import json
import logging
import random
import time
import uuid
from datetime import datetime
from typing import Callable, Optional, AsyncIterator
import yaml
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── In-process async queue (simulation mode) ─────────────────────────────────

_transaction_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)
_alert_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)


class TransactionProducer:
    """
    Produces transaction events to the stream.
    Uses real Kafka if configured, async queue otherwise.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.use_simulation = self.config.get("kafka", {}).get("use_simulation", True)
        self._producer = None

        if not self.use_simulation:
            self._init_kafka()

    def _init_kafka(self):
        try:
            from confluent_kafka import Producer
            self._producer = Producer({
                "bootstrap.servers": self.config["kafka"]["bootstrap_servers"],
                "client.id": "fraud-detection-producer",
                "acks": "1",
                "linger.ms": 5,
                "compression.type": "snappy",
            })
            logger.info("✅ Kafka producer connected")
        except Exception as e:
            logger.warning(f"Kafka unavailable ({e}), falling back to simulation")
            self.use_simulation = True

    async def send_transaction(self, transaction: dict) -> bool:
        """Send a transaction to the stream."""
        transaction.setdefault("transaction_id", f"TXN_{uuid.uuid4().hex[:12].upper()}")
        transaction.setdefault("produced_at", datetime.now().isoformat())

        if self.use_simulation:
            try:
                await asyncio.wait_for(
                    _transaction_queue.put(json.dumps(transaction)), timeout=1.0
                )
                return True
            except asyncio.TimeoutError:
                logger.warning("Transaction queue full, dropping message")
                return False
        else:
            try:
                self._producer.produce(
                    self.config["kafka"]["topic_transactions"],
                    key=transaction["user_id"].encode(),
                    value=json.dumps(transaction).encode(),
                    callback=self._delivery_callback,
                )
                self._producer.poll(0)
                return True
            except Exception as e:
                logger.error(f"Kafka produce error: {e}")
                return False

    def _delivery_callback(self, err, msg):
        if err:
            logger.error(f"Kafka delivery failed: {err}")

    def close(self):
        if self._producer:
            self._producer.flush()


class TransactionConsumer:
    """
    Consumes transactions from the stream and scores them.
    Processes in real-time, emitting scored events and fraud alerts.
    """

    def __init__(self, predictor=None, feature_engine=None, config: Optional[dict] = None):
        self.config = config or load_config()
        self.use_simulation = self.config.get("kafka", {}).get("use_simulation", True)
        self.predictor = predictor
        self.feature_engine = feature_engine
        self._running = False
        self._consumer = None
        self.stats = {
            "processed": 0,
            "fraud_detected": 0,
            "errors": 0,
            "start_time": time.time(),
        }

        if not self.use_simulation:
            self._init_kafka()

    def _init_kafka(self):
        try:
            from confluent_kafka import Consumer
            self._consumer = Consumer({
                "bootstrap.servers": self.config["kafka"]["bootstrap_servers"],
                "group.id": self.config["kafka"]["consumer_group"],
                "auto.offset.reset": "latest",
                "enable.auto.commit": True,
                "max.poll.interval.ms": 300000,
            })
            self._consumer.subscribe([self.config["kafka"]["topic_transactions"]])
            logger.info("✅ Kafka consumer connected")
        except Exception as e:
            logger.warning(f"Kafka unavailable ({e}), falling back to simulation")
            self.use_simulation = True

    async def _process_message(self, raw_message: str) -> Optional[dict]:
        """Parse and score a single transaction message."""
        try:
            transaction = json.loads(raw_message)
        except json.JSONDecodeError:
            self.stats["errors"] += 1
            return None

        if not self.feature_engine or not self.predictor:
            return transaction

        # Compute features
        features = self.feature_engine.compute_features(transaction)
        features["transaction_id"] = transaction.get("transaction_id", "")

        # Score
        result = self.predictor.predict(features)

        # Record transaction in feature store
        self.feature_engine.record_transaction(transaction)

        self.stats["processed"] += 1
        if result.get("is_fraud", False):
            self.stats["fraud_detected"] += 1

            # Emit alert to alert queue
            alert = {
                "alert_id": f"ALT_{uuid.uuid4().hex[:8].upper()}",
                "transaction_id": transaction.get("transaction_id"),
                "user_id": transaction.get("user_id"),
                "amount": transaction.get("amount"),
                "country": transaction.get("country"),
                "fraud_probability": result.get("fraud_probability"),
                "risk_tier": result.get("risk_tier"),
                "alerted_at": datetime.now().isoformat(),
            }
            try:
                _alert_queue.put_nowait(json.dumps(alert))
            except asyncio.QueueFull:
                pass

        return {**transaction, "score": result}

    async def start(self, on_scored: Optional[Callable] = None) -> None:
        """Start consuming and scoring transactions."""
        self._running = True
        logger.info(f"🎧 Consumer started ({'simulation' if self.use_simulation else 'kafka'} mode)")

        if self.use_simulation:
            await self._consume_simulation(on_scored)
        else:
            await self._consume_kafka(on_scored)

    async def _consume_simulation(self, on_scored: Optional[Callable] = None):
        while self._running:
            try:
                raw = await asyncio.wait_for(_transaction_queue.get(), timeout=1.0)
                scored = await self._process_message(raw)
                if scored and on_scored:
                    await on_scored(scored)
                _transaction_queue.task_done()
            except asyncio.TimeoutError:
                await asyncio.sleep(0.01)
            except Exception as e:
                logger.error(f"Consumer error: {e}")
                self.stats["errors"] += 1

    async def _consume_kafka(self, on_scored: Optional[Callable] = None):
        while self._running:
            try:
                msg = self._consumer.poll(timeout=0.5)
                if msg is None:
                    await asyncio.sleep(0)
                    continue
                if msg.error():
                    logger.error(f"Kafka error: {msg.error()}")
                    continue
                scored = await self._process_message(msg.value().decode())
                if scored and on_scored:
                    await on_scored(scored)
            except Exception as e:
                logger.error(f"Kafka consumer error: {e}")
                self.stats["errors"] += 1

    def stop(self):
        self._running = False
        if self._consumer:
            self._consumer.close()

    def get_stats(self) -> dict:
        elapsed = time.time() - self.stats["start_time"]
        return {
            **self.stats,
            "elapsed_seconds": round(elapsed, 1),
            "throughput_tps": round(self.stats["processed"] / max(elapsed, 1), 2),
            "fraud_rate": round(
                self.stats["fraud_detected"] / max(self.stats["processed"], 1), 4
            ),
        }


# ── Stream Simulation Daemon ──────────────────────────────────────────────────

class StreamSimulator:
    """
    Simulates a live transaction stream by generating and queuing transactions.
    Use in demo/testing mode — replaces Kafka in local development.
    """

    def __init__(self, fraud_ratio: float = 0.02):
        from src.data.data_generator import TransactionDataGenerator
        self.generator = TransactionDataGenerator()
        self.fraud_ratio = fraud_ratio
        self.producer = TransactionProducer()
        self._running = False

    async def run(self, tps: int = 10, duration_seconds: Optional[int] = None):
        """
        Simulate a live stream at N transactions per second.

        Args:
            tps: Target transactions per second
            duration_seconds: Stop after N seconds (None = run forever)
        """
        self._running = True
        interval = 1.0 / tps
        start = time.time()
        sent = 0

        logger.info(f"🚀 Stream simulator started: {tps} TPS | fraud_ratio={self.fraud_ratio:.1%}")

        while self._running:
            if duration_seconds and (time.time() - start) >= duration_seconds:
                break

            is_fraud = random.random() < self.fraud_ratio
            txn = self.generator.generate_stream_transaction(is_fraud=is_fraud)
            await self.producer.send_transaction(txn)
            sent += 1

            if sent % 100 == 0:
                elapsed = time.time() - start
                actual_tps = sent / elapsed
                logger.info(f"  Stream: {sent:,} sent | {actual_tps:.1f} TPS | elapsed={elapsed:.0f}s")

            await asyncio.sleep(interval)

        self._running = False
        elapsed = time.time() - start
        logger.info(f"✅ Stream simulator complete: {sent:,} transactions in {elapsed:.1f}s")

    def stop(self):
        self._running = False


async def get_alert_stream() -> AsyncIterator[dict]:
    """Async generator yielding fraud alerts as they arrive."""
    while True:
        try:
            raw = await asyncio.wait_for(_alert_queue.get(), timeout=30.0)
            yield json.loads(raw)
            _alert_queue.task_done()
        except asyncio.TimeoutError:
            yield {"heartbeat": True, "timestamp": datetime.now().isoformat()}
        except Exception as e:
            logger.error(f"Alert stream error: {e}")
            break
