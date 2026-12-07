# Extensibility: Adding Vendors & New QIR Platforms

`qos-engine` ships with built-in code generators via `qos-cli scaffold` so adding a new hardware vendor or frontend QIR/SDK takes seconds and enforces every production contract out of the box.

## Adding a New Quantum Hardware Vendor

Run `qos-cli scaffold vendor`:

```bash
qos-cli scaffold vendor rigetti --topology grid --qubits 16
```

This creates:

1. `qos_engine/virtualizer/backends/rigetti_backend.py` — a full `QuantumBackend` subclass implementing `CouplingMap`, `CalibrationData`, `PhysicalCircuit`, `transpile()`, and `execute()` with an explicit client/executor guard.
2. `tests/unit/test_rigetti_backend.py` — automated `pytest` tests verifying the explicit-backend contract and `QOSEngine(RigettiBackend(...)).execute(...)` integration.

Register and test immediately:

```python
from qos_engine.virtualizer.backends.registry import BackendRegistry
from qos_engine.virtualizer.backends.rigetti_backend import RigettiBackend

registry = BackendRegistry()
registry.register(RigettiBackend(executor=my_rigetti_executor))
```

## Adding a New Frontend QIR / SDK Adapter

Run `qos-cli scaffold adapter`:

```bash
qos-cli scaffold adapter braket --source-type BraketCircuit
```

This creates:

1. `qos_engine/frontend/adapters/braket_adapter.py` — translates instructions and qubits into the canonical Qernel dict schema (`num_qubits`, `num_clbits`, `gates`, `dependencies`) with automatic per-qubit DAG edge generation.
2. `tests/unit/frontend/test_braket_adapter.py` — validates compatibility with `Analyzer` and `OptimizerPipeline`.

```bash
pytest -q tests/unit/frontend/test_braket_adapter.py
```
