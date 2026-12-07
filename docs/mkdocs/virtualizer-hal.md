# Virtualizer & Hardware Abstraction Layer (HAL) Internals

The HAL (`qos_engine/virtualizer/hal.py`) enforces strict vendor isolation and production hardware contracts.

## 1. Core HAL Contracts

* **`CouplingMap`:** Stores a directed adjacency list `List[Tuple[int, int]]` plus `_num_qubits`. Exposes `from_edges()`, `fully_connected(n)`, `get_neighbors(q)`, and `is_connected(q1, q2)`.
* **`CalibrationData`:** Standardizes units across heterogeneous vendors:
  * `readout_errors`: per-qubit SPAM probability $\in [0, 1]$
  * `gate_errors`: average 2-qubit error probability per qubit $\in [0, 1]$
  * `t1_times_us`, `t2_times_us`: coherence times in **microseconds** (converted from seconds via `1e6` in `IBMRuntimeBackend`)
  * `gate_durations_ns`: gate durations in **nanoseconds** (converted from seconds via `1e9`)
* **`PhysicalCircuit`:** Immutable output of `QuantumBackend.transpile()`, carrying `instructions`, `logical_to_physical` layout dict, `depth`, `swap_count`, and backend `metadata`.

## 2. Backend Implementations & Strict Execution Rules

### `IBMRuntimeBackend` (`qos_engine/virtualizer/backends/ibm_runtime_backend.py`)
* **Construction:** Accepts an explicit `QiskitRuntimeService` (`from_service`), an existing Qiskit `BackendV2` (`from_backend`), or credentials (`channel`, `instance`, `token`). Raises `RuntimeError` if neither credentials nor an explicit backend exist.
* **Transpilation:** Delegates layout and routing to `generate_preset_pass_manager(optimization_level=0..3, backend=self._backend)`, converts resulting Qiskit instructions into vendor-neutral `PhysicalCircuit.instructions`, and computes `swap_count`.
* **Execution Reconstruction:** Converts `PhysicalCircuit.instructions` back into a `QuantumCircuit` mapped to IBM basis gates (`h, x, y, z, s, sdg, t, tdg, sx, rx, rz, cx, cz, ecr, swap, id, measure, reset, barrier`) and dispatches via `qiskit_ibm_runtime.SamplerV2(mode=self._backend)`.

### `IonQBackend` (`qos_engine/virtualizer/backends/ionq_backend.py`)
* **Topology:** Exposes `CouplingMap.fully_connected(num_qubits)` (`get_connectivity_type() == "all-to-all"`), compiling circuits with **0 inserted routing SWAPs**.
* **Contract:** Requires an explicit `executor` callable or `IONQ_API_KEY` environment variable, raising `RuntimeError` otherwise.

### `BraketBackend` (`qos_engine/virtualizer/backends/braket_backend.py`)
* **Topology:** Configurable `"grid"`, `"linear"`, or `"all-to-all"` coupling graphs targeting AWS Braket Rigetti, IQM, or IonQ devices.
* **OpenQASM 3.0 Serialization:** `BraketBackend.to_braket_qasm3(physical_circuit)` exports standard AWS Braket QASM 3.0 (`qubit[N] q;`, parameterized rotations, and `c[k] = measure q[i];`).
* **Contract:** Requires an explicit `executor` callable, SDK `client`, or `BRAKET_DEVICE_ARN` / `device_arn`.

### `TopologyRouter` & `BackendRegistry`
* **`TopologyRouter(backend)`:** Explicitly rejects `backend=None` (`ValueError`) and backends lacking `.target`, guaranteeing tests and production workloads never silently fall back to hidden mock providers.
* **`BackendRegistry`:** Thread-safe/case-insensitive lookup map for concrete `QuantumBackend` instances (`register`, `register_many`, `get`, `names`, `remove`).
