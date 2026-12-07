# gRPC Control Plane & Semantic Verification

## Protocol Buffers Service (`qos_engine.proto`)

`QOSEngine` uses `grpcio` / `grpc.aio` instead of REST polling for low-latency binary system-to-system RPC communication:

```protobuf
syntax = "proto3";
package qos_engine;

service QosService {
  rpc SubmitCircuit(SubmitCircuitRequest) returns (SubmitCircuitResponse) {}
  rpc GetQueueStatus(GetQueueStatusRequest) returns (GetQueueStatusResponse) {}
  rpc CancelJob(CancelJobRequest) returns (CancelJobResponse) {}
  rpc GetEngineMetrics(GetEngineMetricsRequest) returns (GetEngineMetricsResponse) {}
}
```

* **`SubmitCircuit`:** Parses OpenQASM 2.0/3.0, profiles DAG depth/gate count, enqueues under `asyncio.Lock`, and aborts with `INVALID_ARGUMENT` on malformed QASM.
* **`GetQueueStatus`:** Returns consistent snapshots of `pending_jobs` and `completed_jobs` along with timestamps and lifecycle status.
* **`CancelJob`:** Cancels a queued job before dispatch (`cancelled=True`, `status="CANCELLED"`) or returns `cancelled=False` with its current status (`COMPLETED`, `RUNNING`, or `NOT_FOUND`).
* **`GetEngineMetrics`:** Emits atomic scheduler counters (`pending_count`, `completed_count`, `failed_count`, `cancelled_count`, `total_submitted`, `avg_service_time_s`) for `qos-cli metrics` and observability exporters.
* **Typed Stubs:** `.pyi` type stubs (`qos_engine_pb2.pyi`) are generated alongside `_pb2.py` and `_pb2_grpc.py` so `mypy` validates all RPC calls statically.

## Semantic Verification (`qos_engine.verification`)

* **`verify_small_circuits_equivalent(original, rewritten, tolerance=1e-10)`:** Converts pure unitary circuits (`num_clbits == 0`) to `qiskit.quantum_info.Operator` matrices and checks max element-wise difference, raising `SemanticVerificationError` on mismatch or unsupported classical operations.
* **`verify_gate_sequence(gates_before, gates_after)`:** Structural histogram verifier for canonical Qernel instruction lists; fails closed whenever `CUSTOM` gates appear or gate counts diverge.
