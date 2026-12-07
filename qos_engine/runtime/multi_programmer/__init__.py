"""Spatial multiprogramming bindings for QOS Runtime."""

from __future__ import annotations

try:
    from qos_mp_core import (
        CompatibilityScorer,
        HardwareTopology,
        MultiProgrammer,
        QernelDescriptor,
    )
except ImportError:  # pragma: no cover - optional native extension
    CompatibilityScorer = None  # type: ignore[assignment,misc]
    HardwareTopology = None  # type: ignore[assignment,misc]
    MultiProgrammer = None  # type: ignore[assignment,misc]
    QernelDescriptor = None  # type: ignore[assignment,misc]

__all__ = [
    "CompatibilityScorer",
    "HardwareTopology",
    "MultiProgrammer",
    "QernelDescriptor",
]
