# Canonical IR & Frontend Adapters

## Canonical Python Qernel Schema

Every frontend adapter outputs an identical dictionary format consumed by `Analyzer`, `OptimizerPipeline`, `Estimator`, `partition_cut_qernel`, and `to_native_qernel`:

```python
{
    "id": "qernel",
    "num_qubits": 3,
    "num_clbits": 0,
    "gates": [
        {
            "gate_id": 0,
            "gate_type": "H",
            "target_qubits": [0],
            "control_qubits": [],
            "params": []
        },
        {
            "gate_id": 1,
            "gate_type": "CX",
            "target_qubits": [1],
            "control_qubits": [0],
            "params": []
        }
    ],
    "dependencies": [(0, 1)],
    "gate_count": {"h": 1, "cx": 1},
    "critical_path_length": 2,
    "entanglement_ratio": 0.5,
    "refined_qir_edges": {"0,1": 1},
    "native_qir_depth": 2,
    "native_non_local_gate_count": 1,
    "native_cut_candidates": [(0, 1, 1)],
}
```

## Supported Frontend Inputs

| Frontend Adapter | Module | Accepted Type | Optional Dependency |
| :--- | :--- | :--- | :--- |
| `OpenQASMAdapter` | `qos_engine.frontend.adapters.openqasm_adapter` | OpenQASM 2.0 & 3.0 strings/files | `qiskit-qasm3-import` (included) |
| `QiskitAdapter` | `qos_engine.frontend.adapters.qiskit_adapter` | `qiskit.QuantumCircuit` | `qiskit` (included) |
| `PennyLaneAdapter` | `qos_engine.frontend.adapters.pennylane_adapter` | `pennylane.tape.QuantumTape` | `pennylane` (lazy optional) |
| `CirqAdapter` | `qos_engine.frontend.adapters.cirq_adapter` | `cirq.Circuit` | `cirq-core` (lazy optional) |

## C++17 Native IR Core (`qos_ir_core`)

Implemented in `qos_engine/ir/core_cpp/qir_core.cpp` and bridged automatically during `QOSEngine.compile()` via `to_native_qernel()`:

* **`GateType` (`uint8_t`) & `GateNode`:** Fast typed representation for Clifford, rotation (`RX/RY/RZ`), entangling (`CX/CY/CZ/SWAP/ISWAP/CCX`), and lifecycle (`MEASURE/RESET/BARRIER/CUSTOM`) operations.
* **`QIR`:** Directed Acyclic Graph enforcing cycle-free dependency edges, Kahn topological layer extraction (`get_layers()`), longest path (`get_critical_path()`), hotspot gate degrees (`get_hotspot_gates()`), and Graphviz export (`to_dot()`).
* **`RefinedQIR`:** Undirected weighted qubit-interaction graph where edge weights equal two-qubit gate counts. Weight-1 edges surface via `get_cut_candidates()`.
* **`Qernel`:** Combines `QIR`, `RefinedQIR`, compile-time `StaticProperties`, and nullable runtime `DynamicProperties` (`fidelity_estimation`, `execution_time_ns`, `qpu_assignment_id`, `layout`).
