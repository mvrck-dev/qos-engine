# Architecture & Polyglot Boundaries

`qos-engine` implements a strict **layered separation of concerns** inspired by *QOS: A Quantum Operating System (TUM, 2024)*.

## Top-to-Bottom Information Flow

```mermaid
sequenceDiagram
    participant User as User / qos-cli
    participant gRPC as QosServiceServicer (:50051)
    participant FE as Frontend & Analyzer
    participant IR as C++17 qos_ir_core
    participant Opt as Optimizer & Rust Core
    participant HAL as Virtualizer (IBM / IonQ)
    participant RT as Scheduler / Bundler / Knitter

    User->>gRPC: SubmitCircuit(OpenQASM)
    gRPC->>FE: Parse & Build Logical Qernel
    FE->>IR: Sync StaticProperties & RefinedQIR
    FE->>Opt: Run 4-Stage Optimization Pipeline
    Opt->>HAL: Map & Route to CouplingMap
    HAL->>RT: Estimate Fidelity & Bundle Jobs
    RT->>User: Unbundled / Knitted Counts via GetQueueStatus
```

## Polyglot Language Responsibilities

| Language | Extension / Package | Responsibilities | Fallback Behavior |
| :--- | :--- | :--- | :--- |
| **Python 3.9–3.11+** | `qos_engine` | SDK adapters, orchestration (`QOSEngine`), analytic estimation, async scheduling, gRPC, CLI | Authoritative orchestration baseline |
| **C++17 (`pybind11`)** | `qos_ir_core`, `qos_mp_core` | Zero-dependency STL `QIR` DAG, `RefinedQIR`, Kahn topological layering, BFS disjoint subgraph bundling | Python `Analyzer` & singleton queue fallback |
| **Rust (`PyO3` / `maturin`)** | `qos_compiler_core` | Wire-commuting inverse cancellation, RZ merging, BFS linear & lookahead SWAP routing | Python `GateCancellationPass` baseline |

!!! warning "Strict HAL Boundary Rule"
    Vendor SDK objects (`qiskit.QuantumCircuit`, `qiskit_ibm_runtime.SamplerV2`, vendor clients) are strictly confined to **Frontend Adapters** and **Virtualizer Backends**. Neither `QOSEngine` internals, `Analyzer`, `OptimizerPipeline`, `Estimator`, nor `Scheduler` depend on vendor-specific classes.
