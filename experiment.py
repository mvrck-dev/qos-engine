"""Standalone runner for the QOS Engine compilation, routing, and scheduling benchmark."""

import asyncio

from qos_engine.benchmark import run_experiment

if __name__ == "__main__":
    asyncio.run(run_experiment())
