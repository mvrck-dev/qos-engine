# QOS Engine

**`qos-engine`** is a hardware-agnostic Quantum Operating System (QOS) compiler, topology router, virtualizer, and asynchronous HRRN scheduler bridging high-level quantum circuits (OpenQASM 2.0/3.0, Qiskit, PennyLane) to physical QPU execution.

## Architecture

1. **Frontend (`qos_engine.frontend`)**: Translates OpenQASM 2.0/3.0, Qiskit `QuantumCircuit`, PennyLane `QuantumTape`, and Cirq `Circuit` into a vendor-neutral Qernel IR, computing DAG dependencies, critical path depth, entanglement ratio, hotspot gates, and the `RefinedQIR` qubit-interaction graph.
2. **Middle-End Optimizer (`qos_engine.optimizer`)**: Applies DAG inverse cancellation, wire-commuting Rust/PyO3 peephole passes (`remove_barriers`, `cancel_adjacent_inverse_pairs`, `merge_rz`, `route_lookahead`), hotspot qubit freezing, and virtual circuit cutting (`partition_cut_qernel`).
3. **Virtualizer & HAL (`qos_engine.virtualizer`)**: Enforces an explicit real-hardware boundary (`QuantumBackend`, `CouplingMap`, `CalibrationData`, `PhysicalCircuit`) with `IBMRuntimeBackend`, `IonQBackend` (all-to-all trapped-ion), and `TopologyRouter`.
4. **Runtime Kernel (`qos_engine.runtime` & `qos_engine.scheduler`)**: Analytic fidelity estimation (`Estimator`), async `HRRNPolicy` / `FormulaPolicy` scheduling, C++17 spatial multiprogramming (`qos_mp_core` via `bundle_jobs()`), and Map-Reduce result recombination (`Knitter`).
5. **Control Plane (`qos_engine.main`, `qos_engine.cli`)**: High-performance `asyncio` gRPC daemon (`SubmitCircuit`, `GetQueueStatus`) paired with the `qos-cli` client.

## Native Acceleration Stack

- **C++17 (`pybind11`)**: `qos_ir_core` (`QIR` DAG, `RefinedQIR`, `Qernel`) and `qos_mp_core` (`MultiProgrammer` spatial bundler).
- **Rust (`PyO3` / `maturin`)**: `qos_compiler_core` (`NativeCircuit` rewrite passes and BFS linear routing).
- **Python Orchestration**: Portable fallback baselines, HAL adapters, gRPC daemon, and CLI.

## Installation

```bash
python -m pip install -e ".[dev]"
python setup.py build_ext --inplace
```

## CLI Usage (`qos-cli`)

Start the gRPC scheduler daemon in one terminal:

```bash
qos-cli serve --listen [::]:50051
```

In another terminal, compile locally, submit circuits, inspect the queue, or run benchmarks:

```bash
# Built-in interactive reference manual right in your terminal
qos-cli docs
qos-cli docs optimizer
qos-cli docs --all

# Preprogrammed explained scenarios, QIR inspector & hardware-agnostic comparisons
qos-cli scenarios
qos-cli run-scenario --all
qos-cli test-qir
qos-cli test-agnostic

# Generate new vendor HAL backends or frontend QIR adapters + tests
qos-cli scaffold vendor rigetti --topology grid --qubits 16
qos-cli scaffold adapter braket --source-type BraketCircuit

# Live interactive operational walkthrough across all Quantum OS layers
qos-cli live --jobs 10

# Built-in interactive reference manual right in your terminal
qos-cli docs
qos-cli docs optimizer
qos-cli docs --all

# Live interactive operational walkthrough across all Quantum OS layers
qos-cli live --jobs 10

# Environment & C++/Rust native core diagnostics
qos-cli doctor

# Local compilation & Qernel profiling (add --partition or --json)
qos-cli compile --circuit path/to/circuit.qasm --budget 2 --partition

# Submit OpenQASM 2.0 / 3.0 job to the gRPC HRRN queue
qos-cli submit --circuit path/to/circuit.qasm --host 127.0.0.1:50051

# Inspect pending and completed jobs, or watch live like htop
qos-cli queue --host 127.0.0.1:50051
qos-cli top --host 127.0.0.1:50051

# Run routing overhead + HRRN vs. FCFS comparative benchmark
qos-cli benchmark --jobs 50
```

## Python API

```python
from qos_engine import QOSEngine

qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
qernel = QOSEngine().compile(qasm, optimization_budget=2)
print(qernel["num_qubits"], qernel["entanglement_ratio"], qernel["gate_count"])
```

Real IBM Quantum hardware execution requires an explicit `QuantumBackend`:

```python
from qiskit_ibm_runtime import QiskitRuntimeService
from qos_engine import IBMRuntimeBackend, QOSEngine

service = QiskitRuntimeService(channel="ibm_quantum_platform")
backend = IBMRuntimeBackend.from_service(service, "ibm_brisbane")
result = QOSEngine(backend).execute(qasm, shots=1024)
print(result.fidelity_estimate, result.metadata["counts"])
```

## Testing & Quality Gates

```bash
pytest -q tests --cov=qos_engine --cov-report=term-missing
flake8 qos_engine
mypy qos_engine
```

## Documentation

- **MkDocs Static Site:** Extensive multi-page documentation lives in [docs/mkdocs/](docs/mkdocs/index.md) (`mkdocs.yml`). Preview locally with `mkdocs serve` or build with `mkdocs build --strict`.
- **Technical Reference PDF:** [docs/QOS-documentation.pdf](docs/QOS-documentation.pdf)
- **Built-In Terminal Manual:** `qos-cli docs --all`
