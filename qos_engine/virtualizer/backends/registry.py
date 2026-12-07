"""Backend registry for concrete vendor hardware adapters."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

from qos_engine.virtualizer.hal import QuantumBackend


class BackendRegistry:
    """Register and resolve hardware backend implementations.

    The registry stores adapter classes or configured adapter instances.
    It never registers fake or mock hardware.
    """

    def __init__(self) -> None:
        self._backends: Dict[str, QuantumBackend] = {}

    def register(self, backend: QuantumBackend) -> None:
        """Register a concrete backend instance."""
        name = str(backend.get_backend_name()).strip()
        if not name:
            raise ValueError("Backend name cannot be empty")
        self._backends[name.lower()] = backend

    def register_many(self, backends: Iterable[QuantumBackend]) -> None:
        """Register multiple concrete backend instances."""
        for backend in backends:
            self.register(backend)

    def get(self, name: str) -> Optional[QuantumBackend]:
        """Resolve a backend by exact case-insensitive name."""
        return self._backends.get(name.lower())

    def names(self) -> list[str]:
        """Return registered backend names in sorted order."""
        return sorted(self._backends)

    def remove(self, name: str) -> None:
        """Remove a registered backend."""
        self._backends.pop(name.lower(), None)
