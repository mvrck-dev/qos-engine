# Virtualizer & Hardware Abstraction Layer (HAL)

The Virtualizer (`qos_engine/virtualizer/hal.py`) enforces the boundary between vendor-neutral QOS compilation and vendor-specific quantum hardware.

## Vendor-Neutral HAL Data Types

| Type | Role | Key Fields / Methods |
| :--- | :--- | :--- |
| `CouplingMap` | Physical qubit graph | `from_edges()`, `fully_connected()`, `get_edges()`, `get_neighbors()`, `is_connected()`, `num_qubits()` |
| `CalibrationData` | Hardware noise snapshot | `readout_errors`, `gate_errors`, `t1_times_us`, `t2_times_us`, `gate_durations_ns`, `last_calibrated` |
| `PhysicalCircuit` | Transpiled vendor-neutral circuit | `num_physical_qubits`, `instructions`, `logical_to_physical`, `backend_name`, `depth`, `swap_count` |
| `QuantumBackend` | Abstract HAL contract | `get_coupling_map()`, `get_calibration_data()`, `get_num_qubits()`, `get_backend_name()`, `get_connectivity_type()`, `transpile()`, `execute()` |

## Concrete Backends

### `IBMRuntimeBackend`

Located in `qos_engine/virtualizer/backends/ibm_runtime_backend.py`:

* Construct via `IBMRuntimeBackend.from_service(service, "ibm_brisbane")` or `IBMRuntimeBackend.from_backend(backend_v2)`.
* Transpiles via `qiskit.transpiler.preset_passmanagers.generate_preset_pass_manager`.
* Executes physical circuits via `qiskit_ibm_runtime.SamplerV2`.

### `IonQBackend`

Located in `qos_engine/virtualizer/backends/ionq_backend.py`:

* Models trapped-ion hardware with `CouplingMap.fully_connected(num_qubits)` (`get_connectivity_type() == "all-to-all"`).
* Maps logical circuits with **0 routing SWAPs**.
* Requires an explicit `executor` callable or `IONQ_API_KEY` environment variable.

### `TopologyRouter` & `BackendRegistry`

* `TopologyRouter(backend)` (`qos_engine/topology.py`) explicitly requires a backend exposing `.target` and raises `ValueError` if `backend=None`.
* `BackendRegistry` (`qos_engine/virtualizer/backends/registry.py`) registers, resolves (case-insensitively), lists, and removes concrete `QuantumBackend` instances.
