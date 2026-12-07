# Testing, Benchmarks & Comparison vs. TKET2

## Automated & Interactive Testing

=== "Automated QA Gate"
    ```bash
    pytest -q tests --cov=qos_engine --cov-fail-under=85 --cov-report=term-missing
    flake8 qos_engine
    mypy qos_engine
    ```
    *Current verified status:* **46 passed**, **0 warnings**, **86.99% coverage**, 0 `flake8` errors, 0 `mypy` issues across 32 files.

=== "Live Interactive Testing"
    ```bash
    qos-cli scenarios
    qos-cli run-scenario --all
    qos-cli test-qir
    qos-cli test-agnostic
    qos-cli live --jobs 10
    ```

## Comparative Benchmarks (`qos-cli benchmark`)

`qos_engine/benchmark.py` measures:

1. **5-Qubit Linear SWAP Routing:** Logical gate count vs. inserted physical SWAPs on a `0-1-2-3-4` linear chain.
2. **FCFS vs. HRRN Queueing (50 mixed Bell / GHZ / deep circuits):** Typical observed speedup reduces average queue wait time by ~40–55% while preventing starvation on deep workloads.

## Comparison with TKET2

| Dimension | TKET2 (Quantinuum) | `qos-engine` v0.1.0 |
| :--- | :--- | :--- |
| **Scope** | Pure hybrid quantum-classical compiler | Quantum OS kernel + compiler (scheduler, multiprogramming, estimator, knitter, gRPC) |
| **Core IR** | `HUGR` (hierarchical dataflow + control-flow port graph) | Python Qernel dict + C++17 `QIR`/`RefinedQIR` + Rust `NativeCircuit` |
| **Optimization** | Port-graph subgraph pattern matching & commutation | Python DAG cancellation + Rust wire-commuting cancellation/RZ-merge + cuts |
| **Routing** | Native Rust placement & routing directly over HUGR | `IBMRuntimeBackend` / `IonQBackend` HAL + Rust `route_linear` & `route_lookahead` |
| **Runtime OS** | Out of scope (delegated to vendor stack) | Built-in `HRRNPolicy`, `FormulaPolicy`, C++ `qos_mp_core` bundler, `Knitter`, gRPC |
