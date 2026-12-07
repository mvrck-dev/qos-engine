"""Command-line interface for QOS Engine (compilation, gRPC queue, daemon, benchmarks)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

import grpc

from qos_engine.main import QOSEngine, run_server
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc


def _read_qasm(path: Optional[str]) -> str:
    if not path:
        print("Error: --circuit is required", file=sys.stderr)
        sys.exit(1)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        print(f"Error reading '{path}': {exc}", file=sys.stderr)
        sys.exit(1)


def _cmd_submit(host: str, circuit_path: Optional[str]) -> None:
    qasm = _read_qasm(circuit_path)
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        res = stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string=qasm))
        print(f"Job ID: {res.job_id}")
        print(f"Status: {res.status}")
    except grpc.RpcError as exc:
        print(f"gRPC Error: {exc.code()} - {exc.details()}", file=sys.stderr)
        sys.exit(1)


def _cmd_queue(host: str) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        res = stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
        print("Pending Jobs:")
        for job in res.pending_jobs:
            print(f"  - [{job.job_id}] {job.status} (Arrived: {job.arrival_time})")
        print("Completed Jobs:")
        for job in res.completed_jobs:
            print(f"  - [{job.job_id}] {job.status} (Arrived: {job.arrival_time})")
    except grpc.RpcError as exc:
        print(f"gRPC Error: {exc.code()} - {exc.details()}", file=sys.stderr)
        sys.exit(1)


def _cmd_compile(circuit_path: Optional[str], budget: int) -> None:
    qasm = _read_qasm(circuit_path)
    qernel = QOSEngine().compile(qasm, optimization_budget=budget)
    summary = {
        "num_qubits": qernel.get("num_qubits"),
        "gate_count": qernel.get("gate_count"),
        "critical_path_length": qernel.get("critical_path_length"),
        "entanglement_ratio": qernel.get("entanglement_ratio"),
        "refined_qir_edges": qernel.get("refined_qir_edges"),
        "num_cuts": qernel.get("num_cuts", 0),
        "native_rust_passes": qernel.get("native_rust_passes", []),
    }
    print(json.dumps(summary, indent=2))


def _cmd_benchmark(num_jobs: int) -> None:
    from qos_engine.benchmark import benchmark_hrrn_vs_fcfs, benchmark_routing_overhead

    logical, swaps = benchmark_routing_overhead()
    print(f"Linear 5q Routing -> logical_gates={logical}, inserted_swaps={swaps}")
    benchmark_hrrn_vs_fcfs(num_jobs=num_jobs)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the qos-cli entry point."""
    parser = argparse.ArgumentParser(prog="qos-cli", description="QOS Engine CLI")
    parser.add_argument("--host", default="127.0.0.1:50051", help="gRPC server address")
    subparsers = parser.add_subparsers(dest="action", required=True)

    p_submit = subparsers.add_parser("submit", help="Submit a QASM circuit to the gRPC scheduler")
    p_submit.add_argument("--circuit", required=False, help="Path to OpenQASM 2.0/3.0 file")
    p_submit.add_argument("--host", default=None, help="Override gRPC server address")

    p_queue = subparsers.add_parser("queue", help="Inspect pending and completed scheduler jobs")
    p_queue.add_argument("--host", default=None, help="Override gRPC server address")

    p_compile = subparsers.add_parser("compile", help="Compile a QASM file locally and print Qernel profile")
    p_compile.add_argument("--circuit", required=False, help="Path to OpenQASM 2.0/3.0 file")
    p_compile.add_argument("--budget", type=int, default=2, help="Optimization budget")

    p_serve = subparsers.add_parser("serve", help="Start the QOS gRPC server and HRRN scheduler loop")
    p_serve.add_argument("--listen", default="[::]:50051", help="Bind address (default [::]:50051)")
    p_serve.add_argument("--no-worker", action="store_true", help="Disable background HRRN dispatch loop")

    p_bench = subparsers.add_parser("benchmark", help="Run routing overhead and HRRN vs FCFS benchmarks")
    p_bench.add_argument("--jobs", type=int, default=50, help="Number of jobs to simulate")

    args = parser.parse_args(argv)
    host = getattr(args, "host", None) or "127.0.0.1:50051"

    if args.action == "submit":
        _cmd_submit(host, args.circuit)
    elif args.action == "queue":
        _cmd_queue(host)
    elif args.action == "compile":
        _cmd_compile(args.circuit, args.budget)
    elif args.action == "serve":
        run_server(listen_addr=args.listen, process_queue=not args.no_worker)
    elif args.action == "benchmark":
        _cmd_benchmark(args.jobs)


__all__ = ["main"]

if __name__ == "__main__":
    main()
