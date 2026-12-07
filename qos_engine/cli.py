"""Rich terminal CLI for QOS Engine (compilation, gRPC queue, daemon, benchmarks, diagnostics)."""

from __future__ import annotations

import argparse
import importlib
import json
import ssl
import sys
from typing import Any, Dict, Optional, Sequence

import grpc
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from qos_engine import __version__
from qos_engine.main import QOSEngine, run_server
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc

console = Console()
err_console = Console(stderr=True)


def _banner() -> None:
    title = Text.assemble(
        ("QOS-ENGINE ", "bold cyan"),
        (f"v{__version__}", "dim white"),
        ("  |  Quantum OS Compiler, Virtualizer & HRRN Kernel", "white"),
    )
    console.print(Panel(title, box=box.ROUNDED, border_style="cyan", padding=(0, 1)))


def _read_qasm(path: Optional[str]) -> str:
    if not path:
        err_console.print("[bold red]Error:[/] --circuit is required")
        sys.exit(1)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        err_console.print(f"[bold red]Error reading '{path}':[/] {exc}")
        sys.exit(1)


def _status_badge(status: str) -> str:
    palette = {
        "QUEUED": "[bold cyan]QUEUED[/]",
        "RUNNING": "[bold yellow]RUNNING[/]",
        "COMPLETED": "[bold green]COMPLETED[/]",
        "FAILED": "[bold red]FAILED[/]",
    }
    return palette.get(status, status)


def _cmd_submit(host: str, circuit_path: Optional[str]) -> None:
    qasm = _read_qasm(circuit_path)
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        with console.status(f"[cyan]Submitting circuit to {host}...[/]", spinner="dots"):
            res = stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string=qasm))
        table = Table(box=box.SIMPLE_HEAD, show_header=False, padding=(0, 1))
        table.add_column("Field", style="bold dim")
        table.add_column("Value")
        table.add_row("Job ID", f"[bold white]{res.job_id}[/]")
        table.add_row("Status", _status_badge(res.status))
        table.add_row("Target", host)
        console.print(Panel(table, title="[bold green]Circuit Queued[/]", border_style="green", expand=False))
        print(f"Job ID: {res.job_id}")
        print(f"Status: {res.status}")
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _render_job_table(title: str, jobs: Sequence[Any], empty_msg: str) -> None:
    print(f"{title}:")
    if not jobs:
        console.print(f"  [dim]{empty_msg}[/]")
        return

    tbl = Table(box=box.ROUNDED, border_style="blue", expand=False)
    tbl.add_column("Job ID", style="bold white")
    tbl.add_column("Status")
    tbl.add_column("Arrival Timestamp", justify="right", style="dim")
    for job in jobs:
        tbl.add_row(job.job_id, _status_badge(job.status), f"{job.arrival_time:.3f}")
        print(f"  - [{job.job_id}] {job.status} (Arrived: {job.arrival_time})")
    console.print(tbl)


def _cmd_queue(host: str) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        with console.status(f"[cyan]Querying queue on {host}...[/]", spinner="dots"):
            res = stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
        _banner()
        _render_job_table("Pending Jobs", res.pending_jobs, "No pending jobs in queue.")
        _render_job_table("Completed Jobs", res.completed_jobs, "No completed jobs yet.")
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _cmd_compile(circuit_path: Optional[str], budget: int, as_json: bool) -> None:
    qasm = _read_qasm(circuit_path)
    with console.status("[cyan]Running Frontend -> Analyzer -> OptimizerPipeline...[/]", spinner="dots"):
        qernel: Dict[str, Any] = QOSEngine().compile(qasm, optimization_budget=budget)

    summary = {
        "num_qubits": qernel.get("num_qubits"),
        "gate_count": qernel.get("gate_count"),
        "critical_path_length": qernel.get("critical_path_length"),
        "entanglement_ratio": qernel.get("entanglement_ratio"),
        "refined_qir_edges": qernel.get("refined_qir_edges"),
        "num_cuts": qernel.get("num_cuts", 0),
        "native_rust_passes": qernel.get("native_rust_passes", []),
    }
    if as_json:
        print(json.dumps(summary, indent=2))
        return

    _banner()
    tbl = Table(title="Qernel Compilation Profile", box=box.ROUNDED, border_style="cyan", expand=False)
    tbl.add_column("Metric", style="bold white")
    tbl.add_column("Value", style="cyan")
    tbl.add_row("Logical Qubits", str(summary["num_qubits"]))
    tbl.add_row("Critical Path Depth", str(summary["critical_path_length"]))
    er = summary["entanglement_ratio"] or 0.0
    tbl.add_row("Entanglement Ratio", f"{er:.3f}")
    tbl.add_row("Gate Histogram", json.dumps(summary["gate_count"]))
    tbl.add_row("Refined QIR Edges", json.dumps(summary["refined_qir_edges"]))
    tbl.add_row("Virtual Cuts", str(summary["num_cuts"]))
    rust_passes = ", ".join(summary["native_rust_passes"]) or "fallback (Python only)"
    tbl.add_row("Rust Native Passes", rust_passes)
    console.print(tbl)


def _cmd_benchmark(num_jobs: int) -> None:
    from qos_engine.benchmark import benchmark_hrrn_vs_fcfs, benchmark_routing_overhead

    _banner()
    with console.status(f"[cyan]Benchmarking linear SWAP routing & {num_jobs}-job queue...[/]", spinner="dots"):
        logical, swaps = benchmark_routing_overhead()
        metrics = benchmark_hrrn_vs_fcfs(num_jobs=num_jobs)

    tbl = Table(
        title=f"Scheduler Benchmark ({num_jobs} Mixed Jobs)",
        box=box.ROUNDED,
        border_style="green",
        expand=False,
    )
    tbl.add_column("Policy", style="bold white")
    tbl.add_column("Avg Wait (s)", justify="right")
    tbl.add_column("Max Wait (s)", justify="right")
    tbl.add_row("FCFS", f"{metrics['fcfs_avg_wait_s']:.3f}", f"{metrics['fcfs_max_wait_s']:.3f}")
    tbl.add_row(
        "[bold green]HRRN[/]",
        f"[bold green]{metrics['hrrn_avg_wait_s']:.3f}[/]",
        f"{metrics['hrrn_max_wait_s']:.3f}",
    )
    console.print(tbl)
    console.print(
        f"[bold]5-Qubit Linear Routing:[/] logical_gates={logical}, inserted_swaps={swaps}"
    )


def _cmd_doctor() -> None:
    _banner()
    tbl = Table(title="QOS Environment & Native Core Diagnostics", box=box.ROUNDED, border_style="cyan", expand=False)
    tbl.add_column("Component", style="bold white")
    tbl.add_column("Status")
    tbl.add_column("Details", style="dim")

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    tbl.add_row("Python", "[bold green]OK[/]", f"{py_ver} ({ssl.OPENSSL_VERSION})")

    modules = [
        ("qiskit", "Frontend parsing & transpilation"),
        ("qiskit_qasm3_import", "OpenQASM 3.0 AST parser"),
        ("qiskit_ibm_runtime", "IBM Quantum hardware HAL"),
        ("grpc", "Async gRPC control plane"),
        ("qos_ir_core", "C++17 PyBind11 QIR / RefinedQIR core"),
        ("qos_mp_core", "C++17 PyBind11 Multi-Programmer bundler"),
        ("qos_compiler_core", "Rust PyO3 peephole & routing core"),
    ]
    for mod_name, desc in modules:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "loaded")
            tbl.add_row(mod_name, "[bold green]READY[/]", f"{desc} ({ver})")
        except ImportError:
            tbl.add_row(mod_name, "[bold yellow]MISSING[/]", desc)
    console.print(tbl)


def _cmd_serve(listen_addr: str, process_queue: bool) -> None:
    _banner()
    worker_state = "[bold green]ACTIVE (HRRN async loop)[/]" if process_queue else "[yellow]DISABLED (--no-worker)[/]"
    info = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    info.add_column("Key", style="bold dim")
    info.add_column("Val")
    info.add_row("gRPC Bind", listen_addr)
    info.add_row("Scheduler", worker_state)
    info.add_row("Stop", "Press Ctrl+C to shut down cleanly")
    console.print(Panel(info, title="[bold cyan]QOS Kernel Daemon Online[/]", border_style="cyan", expand=False))
    run_server(listen_addr=listen_addr, process_queue=process_queue)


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
    p_compile.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_serve = subparsers.add_parser("serve", help="Start the QOS gRPC server and HRRN scheduler loop")
    p_serve.add_argument("--listen", default="[::]:50051", help="Bind address (default [::]:50051)")
    p_serve.add_argument("--no-worker", action="store_true", help="Disable background HRRN dispatch loop")

    p_bench = subparsers.add_parser("benchmark", help="Run routing overhead and HRRN vs FCFS benchmarks")
    p_bench.add_argument("--jobs", type=int, default=50, help="Number of jobs to simulate")

    subparsers.add_parser("doctor", help="Check Python, Qiskit, gRPC, and C++/Rust native extensions")

    args = parser.parse_args(argv)
    host = getattr(args, "host", None) or "127.0.0.1:50051"

    if args.action == "submit":
        _cmd_submit(host, args.circuit)
    elif args.action == "queue":
        _cmd_queue(host)
    elif args.action == "compile":
        _cmd_compile(args.circuit, args.budget, args.as_json)
    elif args.action == "serve":
        _cmd_serve(args.listen, not args.no_worker)
    elif args.action == "benchmark":
        _cmd_benchmark(args.jobs)
    elif args.action == "doctor":
        _cmd_doctor()


__all__ = ["main"]

if __name__ == "__main__":
    main()
