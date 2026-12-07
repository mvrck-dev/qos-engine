# CLI & Live Operational Guide (`qos-cli`)

`qos-cli` is designed as a full interactive developer and operations workstation built with `rich`.

## Complete Command Reference

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `qos-cli doctor` | Inspect Python, OpenSSL, Qiskit, gRPC, and C++/Rust `.so` status | `--ping HOST:PORT`, `--json` |
| `qos-cli docs [TOPIC]` | Read built-in terminal reference pages (`overview`, `frontend`, `ir`, `optimizer`, `hal`, `runtime`, `grpc`, `api`) | `--all` |
| `qos-cli scenarios` | List all 8 preprogrammed explained Quantum OS tests | — |
| `qos-cli run-scenario` | Execute one scenario or `--all` with explanations & metrics | `<key>`, `--all` |
| `qos-cli test-qir` | Inspect any circuit across Python Qernel, C++ QIR DOT, Rust passes, and unitary verifier | `--circuit FILE`, `--qasm TEXT` |
| `qos-cli test-agnostic` | Compare 1 circuit across IBM Linear, IBM Ring, IonQ All-to-All, and Rust Lookahead | `--circuit FILE`, `--qasm TEXT` |
| `qos-cli scaffold vendor` | Generate a new `QuantumBackend` HAL adapter + `pytest` contract tests | `<name>`, `--topology`, `--qubits` |
| `qos-cli scaffold adapter` | Generate a new frontend QIR adapter + `pytest` suite | `<name>`, `--source-type` |
| `qos-cli live` | Execute a live multi-subsystem walkthrough + concurrent gRPC batch stream | `--jobs N` |
| `qos-cli serve` | Start the async gRPC kernel daemon + HRRN scheduler worker loop | `--listen ADDR`, `--no-worker` |
| `qos-cli submit` | Submit an OpenQASM 2.0/3.0 file to the running gRPC server | `--circuit FILE`, `--host ADDR` |
| `qos-cli queue` | Inspect pending and completed jobs | `--host ADDR`, `--json` |
| `qos-cli cancel` | Cancel a pending job in the gRPC scheduler queue | `JOB_ID`, `--host ADDR` |
| `qos-cli metrics` | Inspect live gRPC scheduler throughput & counts | `--host ADDR`, `--json` |
| `qos-cli top` | Auto-refreshing `htop`-style live gRPC queue monitor | `--host ADDR`, `--interval SEC`, `--once` |
| `qos-cli compile` | Compile a QASM file locally and display Qernel profile | `--circuit FILE`, `--budget N`, `--partition`, `--json` |
| `qos-cli profile` | Run ASAP nanosecond timeline & DD window analysis | `--circuit FILE`, `--qasm TEXT` |
| `qos-cli mitigate` | Run SPAM confusion inversion & ZNE noise folding | `--circuit FILE`, `--qasm TEXT` |
| `qos-cli benchmark` | Benchmark 5q linear routing swaps + FCFS vs. HRRN wait times | `--jobs N`, `--json` |

## Interactive Testing & Exploration Workflows

### 1. Run Preprogrammed Explained Scenarios

```bash
qos-cli scenarios
qos-cli run-scenario hardware-agnostic
qos-cli run-scenario --all
```

### 2. Inspect QIR & Hardware-Agnostic Execution on Your Own Circuit

```bash
qos-cli test-qir --circuit my_circuit.qasm
qos-cli test-agnostic --circuit my_circuit.qasm
```

### 3. Two-Terminal Live Daemon + Queue Monitor

=== "Terminal 1 (Kernel Daemon)"
    ```bash
    qos-cli serve --listen [::]:50051
    ```

=== "Terminal 2 (Submit & Watch Live)"
    ```bash
    qos-cli submit --circuit my_circuit.qasm
    qos-cli top --interval 0.5
    ```
