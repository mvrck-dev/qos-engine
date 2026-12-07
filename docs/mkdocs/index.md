# QOS Engine

**`qos-engine`** is a hardware-agnostic Quantum Operating System (QOS) compiler, topology router, virtualizer, and asynchronous HRRN scheduler bridging high-level quantum programs (**OpenQASM 2.0/3.0**, **Qiskit**, **PennyLane**, **Cirq**) to physical Quantum Processing Units (**IBM Quantum Runtime**, **IonQ**, and custom vendor backends).

## Why a Quantum Operating System?

Classical operating systems rely on **preemptive time-slicing** and **state checkpointing**. Both break down in quantum hardware:

1. **No-Cloning Theorem:** Arbitrary quantum states cannot be copied or swapped out to classical RAM mid-execution.
2. **Microsecond Decoherence:** Qubits decay on $T_1 / T_2$ timescales, meaning circuits must be compiled for minimal depth/error and scheduled continuously rather than paused.

`qos-engine` solves this by combining **compiler static analysis** (`QIR`, `RefinedQIR`), **middle-end noise reduction** (commutation, inverse cancellation, frozen qubits, circuit cutting), **vendor-neutral virtualization (HAL)**, and **quantum-native runtime scheduling** (HRRN, fidelity scoring, spatial multiprogramming, result knitting) inside a polyglot **Python + C++17 + Rust** architecture.

## End-to-End Pipeline

```mermaid
flowchart LR
    A["OpenQASM 2/3, Qiskit, PennyLane, Cirq"] --> B["Frontend Adapters + Analyzer"]
    B --> C["C++17 qos_ir_core (QIR / RefinedQIR)"]
    B --> D["OptimizerPipeline + Rust qos_compiler_core"]
    D --> E["Virtualizer HAL (IBMRuntimeBackend / IonQBackend)"]
    E --> F["Estimator + HRRN/Eq.1 Scheduler + qos_mp_core"]
    F --> G["Physical QPU Execution"]
    G --> H["Knitter (Unbundle & Tensor Knit)"]
```

## 60-Second Quickstart

=== "Install & Build"
    ```bash
    git clone https://github.com/mvrck-dev/qos-engine.git
    cd qos-engine
    python3.11 -m venv venv && source venv/bin/activate
    pip install -e ".[dev,docs]"
    python setup.py build_ext --inplace
    ```

=== "CLI Walkthrough"
    ```bash
    qos-cli doctor
    qos-cli docs
    qos-cli scenarios
    qos-cli run-scenario --all
    qos-cli live --jobs 10
    ```

=== "Python SDK"
    ```python
    from qos_engine import QOSEngine

    qasm = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
    qernel = QOSEngine().compile(qasm, optimization_budget=2)
    print(qernel["num_qubits"], qernel["entanglement_ratio"], qernel["gate_count"])
    ```

## Key Capabilities

| Layer | Technology | Highlights |
| :--- | :--- | :--- |
| **Frontend** | Python | OpenQASM 2/3, Qiskit, PennyLane, Cirq adapters + 4-pass DAG `Analyzer` |
| **Native IR** | C++17 (`pybind11`) | `qos_ir_core`: `QIR` DAG, `RefinedQIR` interaction graph, DOT export, cut candidates |
| **Optimizer** | Python + Rust (`PyO3`) | `qos_compiler_core`: disjoint-wire inverse cancellation, `merge_rz`, `route_lookahead`, cutting |
| **HAL** | Python ABC | Explicit real-backend contract (`IBMRuntimeBackend`, `IonQBackend`, `TopologyRouter`) |
| **Runtime** | Python + C++17 | `Estimator`, `HRRNPolicy`, Paper Eq. 1 `FormulaPolicy`, `qos_mp_core` bundler, `Knitter` |
| **Control Plane** | gRPC + `rich` CLI | Async `QosService` daemon, `qos-cli top`, `docs`, `live`, `scenarios`, `scaffold` |
