# Canonical IR, Frontends & C++17 `qos_ir_core` Internals

This section documents the exact data schemas, graph algorithms, and translation rules implemented in `qos_engine/frontend/` and `qos_engine/ir/core_cpp/qir_core.cpp`.

## 1. Canonical Python Qernel Dictionary Schema

Every frontend adapter outputs a vendor-neutral dictionary. Downstream passes mutate or enrich it without importing any SDK types:

```python
{
    "id": "qernel",
    "num_qubits": 3,
    "num_clbits": 0,
    "gates": [
        {
            "gate_id": 0,
            "gate_type": "H",             # Canonical uppercase token
            "target_qubits": [0],
            "control_qubits": [],         # Empty for 1-qubit, SWAP, measure, barrier
            "params": []                  # Floating-point angles in radians
        },
        {
            "gate_id": 1,
            "gate_type": "CX",
            "target_qubits": [1],
            "control_qubits": [0],
            "params": []
        }
    ],
    "dependencies": [(0, 1)],             # Directed DAG edges (pred_id, succ_id)
    "gate_count": {"h": 1, "cx": 1},

    # Enriched by Analyzer:
    "gate_degrees": {0: 1, 1: 1},
    "hotspot_gate_ids": [],
    "num_two_qubit_gates": 1,
    "entanglement_ratio": 0.5,
    "critical_path_length": 2,
    "refined_qir_edges": {"0,1": 1},

    # Enriched by Optimizer & C++17 qos_ir_core:
    "native_rust_passes": ["remove_barriers", "cancel_adjacent_inverse_pairs", "merge_rz"],
    "native_qir_depth": 2,
    "native_non_local_gate_count": 1,
    "native_cut_candidates": [(0, 1, 1)],
}
```

## 2. Frontend Adapter Translation Mechanics

### `OpenQASMAdapter` (`qos_engine/frontend/adapters/openqasm_adapter.py`)
1. `validate_qasm()` scans for the first non-blank, non-`//` line and checks for an `OPENQASM` version header.
2. `_is_qasm3()` routes `OPENQASM 3*` to `qiskit.qasm3.loads()` (powered by `qiskit-qasm3-import`) and OpenQASM 2.0 to `qiskit.qasm2.loads()`. When `strict_qasm3=False` and `qasm3` is unavailable, it logs a warning and falls back to QASM 2.
3. Immediately hands the parsed `QuantumCircuit` to `QiskitAdapter.convert()` so no Qiskit AST escapes the frontend.

### `QiskitAdapter`, `PennyLaneAdapter`, `CirqAdapter`, and `QuilAdapter`
* **`QiskitAdapter`:** Converts via `circuit_to_dag()`, iterates `dag.topological_op_nodes()`, splits control/target wires (`CX`/`CY`/`CZ` -> 1 control; `CCX` -> 2 controls; all others -> target list), and builds minimal per-qubit dependency chains (`last_gate_by_qubit`).
* **`PennyLaneAdapter` & `CirqAdapter`:** Lazily import optional SDKs at construction time (`is_available()`), map wire labels or `cirq.Qid` objects into dense `0..n-1` indices, extract rotation angles (`op.parameters` or `gate.rads` / `gate.exponent`), and construct per-qubit wire edges.
* **`QuilAdapter` (`qos_engine/frontend/adapters/quil_adapter.py`):** Zero-dependency Rigetti Quil parser supporting `PRAGMA`/`DECLARE`, symbolic `pi` rotation angles (`RX(pi/2)`, `RZ(0.25)`), multi-qubit control gates (`CNOT`, `CZ`, `CCNOT`, `SWAP`), `MEASURE`, and `RESET` into canonical Qernel dicts.

## 3. Frontend `Analyzer` Algorithms (`qos_engine/frontend/analyzer.py`)

| Pass | Algorithm & Implementation Logic | Complexity |
| :--- | :--- | :--- |
| **`HotspotGatePass`** | Counts `degree(v) = in_degree(v) + out_degree(v)` over `dependencies`; flags `gate_id` where `degree(v) > threshold` (default `3`). | $O(V + E)$ |
| **`EntanglementRatioPass`** | Filters out `{"MEASURE", "RESET", "BARRIER", "UNKNOWN"}` from numerator and denominator; computes $\text{ER} = \frac{\lvert\text{2Q unitary gates}\rvert}{\lvert\text{unitary gates}\rvert} \in [0, 1]$. | $O(V)$ |
| **`CriticalPathPass`** | Runs **Kahn's topological BFS longest-path DP**: initializes `dp[v] = 1`, relaxes `dp[succ] = max(dp[succ], dp[node] + 1)` as zero-in-degree frontiers pop. | $O(V + E)$ |
| **`RefinedQIRPass`** | Builds undirected weighted graph `"qi,qj"` ($q_i < q_j$). For 3-qubit gates (`CCX`), emits all $\binom{3}{2} = 3$ qubit-pair edges. | $O(V)$ |

## 4. C++17 Native Core (`qos_engine/ir/core_cpp/qir_core.cpp`)

`qos_ir_core` provides zero-copy STL-backed structures exposed via `pybind11`:

* **Cycle-Safe DAG Insertion (`QIR::add_dependency_edge`):** Before inserting $(u, v)$, executes BFS `is_reachable(v, u)` to guarantee acyclicity and throws `ValueError` if adding $(u, v)$ would create a cycle.
* **Kahn Level Decomposition (`QIR::get_layers`):** Drains each zero-in-degree wave into a sorted layer `L_i`, returning parallel execution layers where `depth() == layers.size()`.
* **Critical-Path Backtracking (`QIR::get_critical_path`):** Runs forward DP in `topological_order()` storing `dist[v]` and predecessor pointers `prev[v]`, then reconstructs the exact sequence of gate IDs on the longest chain.
* **Path-Count Degree (`QIR::get_degree`):** Uses memoized forward topological DP (`count_paths_to`) and reverse topological DP (`count_paths_from`) to count control-flow paths passing through each gate.
* **Cut Candidate Extraction (`RefinedQIR::get_cut_candidates`):** Iterates the undirected qubit-pair hash map (canonical `(min(q1, q2), max(q1, q2))` keys) and returns all edges with `weight == 1`—bridges whose removal disconnects qubit partitions.
