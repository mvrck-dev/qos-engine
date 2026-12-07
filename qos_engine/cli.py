"""Rich terminal CLI for QOS Engine (compilation, gRPC queue, daemon, live ops, docs)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import ssl
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import grpc
from grpc import aio
from qiskit.providers.fake_provider import GenericBackendV2
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from qos_engine import (
    IBMRuntimeBackend,
    IonQBackend,
    QOSEngine,
    QubitTimelineProfiler,
    ReadoutMitigator,
    ZeroNoiseExtrapolator,
    __version__,
)
from qos_engine.cli_docs import list_topics, show_docs
from qos_engine.cli_scaffold import scaffold_adapter, scaffold_vendor
from qos_engine.cli_scenarios import (
    _parse_qasm_to_qc,
    list_scenario_keys,
    run_scenarios,
    show_scenarios,
    test_hardware_agnostic,
    test_qir_pipeline,
)
from qos_engine.main import QosServiceServicer, run_server
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc
from qos_engine.runtime.knitter import Knitter, KnitTask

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


def _cmd_queue(host: str, as_json: bool = False) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        with console.status(f"[cyan]Querying queue on {host}...[/]", spinner="dots"):
            res = stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
        if as_json:
            payload = {
                "pending_jobs": [
                    {"job_id": j.job_id, "status": j.status, "arrival_time": j.arrival_time}
                    for j in res.pending_jobs
                ],
                "completed_jobs": [
                    {"job_id": j.job_id, "status": j.status, "arrival_time": j.arrival_time}
                    for j in res.completed_jobs
                ],
            }
            print(json.dumps(payload, indent=2))
            return

        _banner()
        _render_job_table("Pending Jobs", res.pending_jobs, "No pending jobs in queue.")
        _render_job_table("Completed Jobs", res.completed_jobs, "No completed jobs yet.")
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _build_top_view(host: str, res: Any) -> Panel:
    tbl = Table(box=box.SIMPLE_HEAVY, expand=True)
    tbl.add_column("Queue", style="bold white", width=10)
    tbl.add_column("Job ID", style="cyan", width=12)
    tbl.add_column("Status", width=14)
    tbl.add_column("Arrival Time", justify="right", style="dim")
    for j in res.pending_jobs:
        tbl.add_row("PENDING", j.job_id, _status_badge(j.status), f"{j.arrival_time:.3f}")
    for j in list(res.completed_jobs)[-15:]:
        tbl.add_row("DONE", j.job_id, _status_badge(j.status), f"{j.arrival_time:.3f}")
    if not res.pending_jobs and not res.completed_jobs:
        tbl.add_row("-", "[dim]empty[/]", "-", "-")
    return Panel(
        tbl,
        title=(
            f"[bold cyan]QOS Live Monitor[/] ({host})  "
            f"pending={len(res.pending_jobs)} completed={len(res.completed_jobs)}"
        ),
        border_style="cyan",
    )


def _cmd_top(host: str, interval: float, once: bool) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        if once:
            res = stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
            console.print(_build_top_view(host, res))
            return
        with Live(console=console, refresh_per_second=4) as live:
            while True:
                res = stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
                live.update(_build_top_view(host, res))
                time.sleep(interval)
    except KeyboardInterrupt:
        console.print("[dim]Stopped live queue monitor.[/]")
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _cmd_compile(circuit_path: Optional[str], budget: int, partition: bool, as_json: bool) -> None:
    qasm = _read_qasm(circuit_path)
    engine = QOSEngine()
    with console.status("[cyan]Running Frontend -> Analyzer -> OptimizerPipeline...[/]", spinner="dots"):
        qernel: Dict[str, Any] = engine.compile(qasm, optimization_budget=budget)
        sub_qernels = engine.compile_and_partition(qasm, optimization_budget=budget) if partition else []

    summary: Dict[str, Any] = {
        "num_qubits": qernel.get("num_qubits"),
        "gate_count": qernel.get("gate_count"),
        "critical_path_length": qernel.get("critical_path_length"),
        "entanglement_ratio": qernel.get("entanglement_ratio"),
        "refined_qir_edges": qernel.get("refined_qir_edges"),
        "num_cuts": qernel.get("num_cuts", 0),
        "native_rust_passes": qernel.get("native_rust_passes", []),
        "native_qir_depth": qernel.get("native_qir_depth"),
    }
    if partition:
        summary["partitions"] = [
            {"id": sq["id"], "num_qubits": sq["num_qubits"], "qubit_map": sq["qubit_map"]}
            for sq in sub_qernels
        ]

    if as_json:
        print(json.dumps(summary, indent=2))
        return

    _banner()
    tbl = Table(title="Qernel Compilation Profile", box=box.ROUNDED, border_style="cyan", expand=False)
    tbl.add_column("Metric", style="bold white")
    tbl.add_column("Value", style="cyan")
    tbl.add_row("Logical Qubits", str(summary["num_qubits"]))
    tbl.add_row("Critical Path Depth", str(summary["critical_path_length"]))
    if summary["native_qir_depth"] is not None:
        tbl.add_row("C++ QIR Depth", str(summary["native_qir_depth"]))
    er = summary["entanglement_ratio"] or 0.0
    tbl.add_row("Entanglement Ratio", f"{er:.3f}")
    tbl.add_row("Gate Histogram", json.dumps(summary["gate_count"]))
    tbl.add_row("Refined QIR Edges", json.dumps(summary["refined_qir_edges"]))
    tbl.add_row("Virtual Cuts", str(summary["num_cuts"]))
    rust_passes = ", ".join(summary["native_rust_passes"]) or "fallback (Python only)"
    tbl.add_row("Rust Native Passes", rust_passes)
    if partition:
        tbl.add_row("Cut Partitions", json.dumps(summary["partitions"]))
    console.print(tbl)


def _cmd_benchmark(num_jobs: int, as_json: bool = False) -> None:
    from qos_engine.benchmark import benchmark_hrrn_vs_fcfs, benchmark_routing_overhead

    with console.status(f"[cyan]Benchmarking linear SWAP routing & {num_jobs}-job queue...[/]", spinner="dots"):
        logical, swaps = benchmark_routing_overhead()
        metrics = benchmark_hrrn_vs_fcfs(num_jobs=num_jobs)

    if as_json:
        print(json.dumps({"logical_gates": logical, "inserted_swaps": swaps, **metrics}, indent=2))
        return

    _banner()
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
    console.print(f"[bold]5-Qubit Linear Routing:[/] logical_gates={logical}, inserted_swaps={swaps}")


def _cmd_doctor(ping_host: Optional[str] = None, as_json: bool = False) -> None:
    modules = [
        ("qiskit", "Frontend parsing & transpilation"),
        ("qiskit_qasm3_import", "OpenQASM 3.0 AST parser"),
        ("qiskit_ibm_runtime", "IBM Quantum hardware HAL"),
        ("grpc", "Async gRPC control plane"),
        ("qos_ir_core", "C++17 PyBind11 QIR / RefinedQIR core"),
        ("qos_mp_core", "C++17 PyBind11 Multi-Programmer bundler"),
        ("qos_compiler_core", "Rust PyO3 peephole & routing core"),
        ("cirq", "Optional Cirq frontend adapter"),
        ("pennylane", "Optional PennyLane frontend adapter"),
    ]
    report: List[Dict[str, str]] = [
        {
            "component": "python",
            "status": "OK",
            "details": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} "
                       f"({ssl.OPENSSL_VERSION})",
        }
    ]
    for mod_name, desc in modules:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "loaded")
            report.append({"component": mod_name, "status": "READY", "details": f"{desc} ({ver})"})
        except ImportError:
            status = "OPTIONAL" if mod_name in {"cirq", "pennylane"} else "MISSING"
            report.append({"component": mod_name, "status": status, "details": desc})

    if ping_host:
        try:
            ch = grpc.insecure_channel(ping_host)
            grpc.channel_ready_future(ch).result(timeout=1.5)
            report.append({"component": "grpc_daemon", "status": "ONLINE", "details": ping_host})
        except Exception:
            report.append({"component": "grpc_daemon", "status": "OFFLINE", "details": ping_host})

    if as_json:
        print(json.dumps(report, indent=2))
        return

    _banner()
    tbl = Table(title="QOS Environment & Native Core Diagnostics", box=box.ROUNDED, border_style="cyan", expand=False)
    tbl.add_column("Component", style="bold white")
    tbl.add_column("Status")
    tbl.add_column("Details", style="dim")
    for row in report:
        st = row["status"]
        badge = {
            "OK": "[bold green]OK[/]",
            "READY": "[bold green]READY[/]",
            "ONLINE": "[bold green]ONLINE[/]",
            "OPTIONAL": "[dim yellow]OPTIONAL[/]",
        }.get(st, f"[bold red]{st}[/]")
        tbl.add_row(row["component"], badge, row["details"])
    console.print(tbl)


def _cmd_live(num_jobs: int) -> None:
    """Run an end-to-end live Quantum OS operational exercise across all layers."""
    _banner()
    console.print(Panel(
        "[bold]Live Operational Suite[/] — exercising real compilation, Rust commutation & routing, "
        "IBM vs IonQ HAL transpilation, C++ spatial multiprogramming, Knitter, and gRPC HRRN dispatch.",
        border_style="green",
        box=box.ROUNDED,
    ))

    qasm3 = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n'
        'rz(0.25) q[0]; x q[1]; rz(0.5) q[0]; h q[2]; cx q[0], q[3]; cx q[2], q[3];'
    )
    engine = QOSEngine()
    qernel = engine.compile(qasm3, optimization_budget=2)
    partitions = engine.compile_and_partition(qasm3, optimization_budget=2)

    # Multi-vendor HAL comparison (IBM linear vs IonQ all-to-all)
    from qiskit import qasm3 as q3
    qc = q3.loads(qasm3)
    ibm = IBMRuntimeBackend.from_backend(
        GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=11)
    )
    ionq = IonQBackend(num_qubits=11, executor=lambda p, shots: {"0000": shots})
    phys_ibm = ibm.transpile(qc, optimization_level=2)
    phys_ionq = ionq.transpile(qc, optimization_level=2)

    # Rust lookahead routing check
    import qos_compiler_core
    rc = qos_compiler_core.NativeCircuit(4)
    rc.add_gate("rz", [0], [0.2])
    rc.add_gate("x", [1])
    rc.add_gate("rz", [0], [0.3])
    merged = rc.merge_rz()
    rc.add_gate("cx", [0, 3])
    lookahead_swaps = rc.route_lookahead([(0, 1), (1, 2), (2, 3)], lookahead_depth=5)

    # Knitter tensor recombination check
    with Knitter(num_workers=2) as knitter:
        dist = knitter.knit(
            [
                KnitTask("p0", {"0": 75, "1": 25}, num_qubits=1, cut_index=0),
                KnitTask("p1", {"00": 50, "11": 50}, num_qubits=2, cut_index=1),
            ],
            original_num_qubits=3,
        )

    ops_tbl = Table(title="Live Subsystem Execution Summary", box=box.ROUNDED, border_style="cyan")
    ops_tbl.add_column("Subsystem", style="bold white")
    ops_tbl.add_column("Observed Live Result", style="green")
    ops_tbl.add_row("QOSEngine + C++ QIR", f"qubits={qernel['num_qubits']}, depth={qernel.get('native_qir_depth')}, "
                                           f"partitions={len(partitions)}")
    ops_tbl.add_row("Rust qos_compiler_core", f"wire-commuting rz_merged={merged}, lookahead_swaps={lookahead_swaps}")
    ops_tbl.add_row("IBM HAL (5q linear)", f"depth={phys_ibm.depth}, swaps={phys_ibm.swap_count}")
    ops_tbl.add_row("IonQ HAL (all-to-all)", f"depth={phys_ionq.depth}, swaps={phys_ionq.swap_count}")
    ops_tbl.add_row("Knitter Map-Reduce", f"states={len(dist)}, prob_sum={sum(dist.values()):.4f}")
    console.print(ops_tbl)

    # Live embedded gRPC server + concurrent job stream
    async def _stream_grpc() -> None:
        servicer = QosServiceServicer()
        server = aio.server()
        qos_engine_pb2_grpc.add_QosServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        worker = asyncio.create_task(servicer.scheduler.run(poll_interval_s=0.01))
        t0 = time.perf_counter()
        try:
            async with aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = qos_engine_pb2_grpc.QosServiceStub(channel)
                sub_tasks = [
                    stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string=qasm3))
                    for _ in range(num_jobs)
                ]
                responses = await asyncio.gather(*sub_tasks)
                with Live(console=console, refresh_per_second=8) as live:
                    while True:
                        st = await stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
                        live.update(_build_top_view(f"127.0.0.1:{port}", st))
                        if len(st.completed_jobs) >= len(responses):
                            break
                        await asyncio.sleep(0.05)
        finally:
            servicer.scheduler.stop()
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
            await server.stop(0)
        elapsed = time.perf_counter() - t0
        console.print(
            f"[bold green]Live gRPC Batch Complete:[/] {num_jobs} OpenQASM 3.0 jobs scheduled & "
            f"completed in {elapsed:.3f}s ({num_jobs / max(elapsed, 1e-6):.1f} jobs/s)."
        )

    asyncio.run(_stream_grpc())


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


def _cmd_cancel(host: str, job_id: str) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        res = stub.CancelJob(qos_engine_pb2.CancelJobRequest(job_id=job_id))
        color = "green" if res.cancelled else "yellow"
        console.print(
            Panel(
                f"Job ID: [bold]{res.job_id}[/]  |  Cancelled: [{color}]{res.cancelled}[/]  |  "
                f"Status: [bold]{res.status}[/]",
                border_style=color,
                expand=False,
            )
        )
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _cmd_metrics(host: str, as_json: bool = False) -> None:
    channel = grpc.insecure_channel(host)
    stub = qos_engine_pb2_grpc.QosServiceStub(channel)
    try:
        m = stub.GetEngineMetrics(qos_engine_pb2.GetEngineMetricsRequest())
        data = {
            "pending_count": m.pending_count,
            "completed_count": m.completed_count,
            "failed_count": m.failed_count,
            "cancelled_count": m.cancelled_count,
            "total_submitted": m.total_submitted,
            "avg_service_time_s": m.avg_service_time_s,
        }
        if as_json:
            print(json.dumps(data, indent=2))
            return
        _banner()
        tbl = Table(title=f"QOS Kernel Telemetry ({host})", box=box.ROUNDED, border_style="cyan", expand=False)
        tbl.add_column("Metric", style="bold white")
        tbl.add_column("Value", justify="right", style="cyan")
        for k, v in data.items():
            tbl.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
        console.print(tbl)
    except grpc.RpcError as exc:
        err_console.print(f"[bold red]gRPC Error ({exc.code()}):[/] {exc.details()}")
        sys.exit(1)


def _cmd_profile(qasm_src: str) -> None:
    _banner()
    qc = _parse_qasm_to_qc(qasm_src)
    n = max(qc.num_qubits, 5)
    ibm = IBMRuntimeBackend.from_backend(
        GenericBackendV2(num_qubits=n, coupling_map=[[i, i + 1] for i in range(n - 1)], seed=5)
    )
    phys = ibm.transpile(qc, optimization_level=2)
    prof = QubitTimelineProfiler(dd_threshold_ns=200.0).profile(phys, ibm.get_calibration_data())

    tbl = Table(title="Hardware ASAP Timeline Profile", box=box.ROUNDED, border_style="cyan", expand=False)
    tbl.add_column("Metric", style="bold white")
    tbl.add_column("Value", style="cyan")
    tbl.add_row("Critical Path (ns)", f"{prof.critical_path_ns:.1f}")
    tbl.add_row("Total Active (ns)", f"{prof.total_active_ns:.1f}")
    tbl.add_row("Parallelism Utilization", f"{prof.parallelism_utilization * 100:.1f}%")
    tbl.add_row("Scheduled Slots", str(len(prof.slots)))
    tbl.add_row("Idle Windows", str(len(prof.idle_windows)))
    tbl.add_row("DD Insertion Hints", str(len(prof.dd_hints)))
    console.print(tbl)


def _cmd_mitigate(qasm_src: str) -> None:
    _banner()
    qc = _parse_qasm_to_qc(qasm_src)
    ionq = IonQBackend(num_qubits=max(qc.num_qubits, 4), executor=lambda p, s: {"0" * qc.num_qubits: s})
    cal = ionq.get_calibration_data()
    raw_counts = {"00": 820, "01": 60, "10": 50, "11": 70} if qc.num_qubits >= 2 else {"0": 900, "1": 100}
    mitigated = ReadoutMitigator().mitigate(raw_counts, cal)
    folded3 = ZeroNoiseExtrapolator.fold_circuit(qc, scale_factor=3)
    zne_est = ZeroNoiseExtrapolator.extrapolate([1.0, 3.0, 5.0], [0.88, 0.72, 0.56], order=1)

    tbl = Table(title="Error Mitigation & ZNE Analysis", box=box.ROUNDED, border_style="green", expand=False)
    tbl.add_column("Method", style="bold white")
    tbl.add_column("Result", style="green")
    tbl.add_row("ReadoutMitigator (SPAM)", json.dumps({k: round(v, 4) for k, v in mitigated.items()}))
    tbl.add_row("ZNE Unitary Fold (lambda=3)", f"original_depth={qc.depth()} -> folded_depth={folded3.depth()}")
    tbl.add_row("Richardson ZNE (lambda->0)", f"extrapolated_expectation={zne_est:.4f}")
    console.print(tbl)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the qos-cli entry point."""
    epilog = (
        "Examples:\n"
        "  qos-cli doctor\n"
        "  qos-cli docs optimizer\n"
        "  qos-cli scenarios && qos-cli run-scenario --all\n"
        "  qos-cli test-qir && qos-cli test-agnostic\n"
        "  qos-cli scaffold vendor rigetti --topology grid --qubits 16\n"
        "  qos-cli scaffold adapter braket --source-type BraketCircuit\n"
        "  qos-cli live --jobs 12\n"
    )
    parser = argparse.ArgumentParser(
        prog="qos-cli",
        description="QOS Engine CLI — Quantum OS Compiler, Virtualizer & HRRN Kernel",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1:50051", help="gRPC server address")
    subparsers = parser.add_subparsers(dest="action", required=True)

    p_submit = subparsers.add_parser("submit", help="Submit a QASM circuit to the gRPC scheduler")
    p_submit.add_argument("--circuit", required=False, help="Path to OpenQASM 2.0/3.0 file")
    p_submit.add_argument("--host", default=None, help="Override gRPC server address")

    p_queue = subparsers.add_parser("queue", help="Inspect pending and completed scheduler jobs")
    p_queue.add_argument("--host", default=None, help="Override gRPC server address")
    p_queue.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_top = subparsers.add_parser("top", help="Live auto-refreshing gRPC queue monitor")
    p_top.add_argument("--host", default=None, help="Override gRPC server address")
    p_top.add_argument("--interval", type=float, default=0.5, help="Refresh interval in seconds")
    p_top.add_argument("--once", action="store_true", help="Render a single snapshot and exit")

    p_compile = subparsers.add_parser("compile", help="Compile a QASM file locally and print Qernel profile")
    p_compile.add_argument("--circuit", required=False, help="Path to OpenQASM 2.0/3.0 file")
    p_compile.add_argument("--budget", type=int, default=2, help="Optimization budget")
    p_compile.add_argument("--partition", action="store_true", help="Split cut sub-Qernels")
    p_compile.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_serve = subparsers.add_parser("serve", help="Start the QOS gRPC server and HRRN scheduler loop")
    p_serve.add_argument("--listen", default="[::]:50051", help="Bind address (default [::]:50051)")
    p_serve.add_argument("--no-worker", action="store_true", help="Disable background HRRN dispatch loop")

    p_bench = subparsers.add_parser("benchmark", help="Run routing overhead and HRRN vs FCFS benchmarks")
    p_bench.add_argument("--jobs", type=int, default=50, help="Number of jobs to simulate")
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_doc = subparsers.add_parser("doctor", help="Check Python, Qiskit, gRPC, and C++/Rust native extensions")
    p_doc.add_argument("--ping", default=None, help="Optional gRPC host:port to probe")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_docs = subparsers.add_parser("docs", help="Read in-depth documentation directly in the terminal")
    p_docs.add_argument("topic", nargs="?", choices=list_topics(), help="Documentation section")
    p_docs.add_argument("--all", action="store_true", dest="show_all", help="Print all documentation sections")

    p_live = subparsers.add_parser("live", help="Run live interactive multi-layer Quantum OS suite")
    p_live.add_argument("--jobs", type=int, default=10, help="Concurrent gRPC jobs to stream")

    subparsers.add_parser("scenarios", help="List preprogrammed explained Quantum OS scenarios")

    p_run_sc = subparsers.add_parser("run-scenario", help="Run one or all explained scenarios")
    p_run_sc.add_argument("name", nargs="?", choices=list_scenario_keys(), help="Scenario key")
    p_run_sc.add_argument("--all", action="store_true", dest="run_all", help="Run every scenario")

    p_tqir = subparsers.add_parser("test-qir", help="Inspect & validate QASM across Python/C++/Rust QIRs")
    p_tqir.add_argument("--circuit", default=None, help="Path to OpenQASM file (optional sample if omitted)")
    p_tqir.add_argument("--qasm", default=None, help="Inline OpenQASM string")

    p_tagn = subparsers.add_parser("test-agnostic", help="Run one circuit across IBM, Rust, and IonQ targets")
    p_tagn.add_argument("--circuit", default=None, help="Path to OpenQASM file (optional sample if omitted)")
    p_tagn.add_argument("--qasm", default=None, help="Inline OpenQASM string")

    p_scaf = subparsers.add_parser("scaffold", help="Generate a new hardware vendor backend or QIR adapter")
    scaf_sub = p_scaf.add_subparsers(dest="kind", required=True)
    p_scaf_v = scaf_sub.add_parser("vendor", help="Scaffold a QuantumBackend HAL adapter + pytest suite")
    p_scaf_v.add_argument("name", help="Vendor name (e.g. rigetti, braket)")
    p_scaf_v.add_argument("--topology", default="grid", choices=["linear", "grid", "heavy-hex", "all-to-all"])
    p_scaf_v.add_argument("--qubits", type=int, default=16, help="Qubit count")
    p_scaf_v.add_argument("--out-dir", default=".", help="Project root directory")

    p_scaf_a = scaf_sub.add_parser("adapter", help="Scaffold a frontend QIR adapter + pytest suite")
    p_scaf_a.add_argument("name", help="Platform/QIR name (e.g. quil, braket)")
    p_scaf_a.add_argument("--source-type", default="Circuit", help="Source circuit class name")
    p_scaf_a.add_argument("--out-dir", default=".", help="Project root directory")

    p_cancel = subparsers.add_parser("cancel", help="Cancel a pending job on the gRPC server")
    p_cancel.add_argument("job_id", help="Queued job ID")
    p_cancel.add_argument("--host", default=None, help="Override gRPC server address")

    p_metrics = subparsers.add_parser("metrics", help="Fetch aggregate scheduler telemetry via gRPC")
    p_metrics.add_argument("--host", default=None, help="Override gRPC server address")
    p_metrics.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON output")

    p_prof = subparsers.add_parser("profile", help="Profile nanosecond ASAP schedule & DD idle hints")
    p_prof.add_argument("--circuit", default=None, help="Path to OpenQASM file")
    p_prof.add_argument("--qasm", default=None, help="Inline OpenQASM string")

    p_mit = subparsers.add_parser("mitigate", help="Demonstrate SPAM readout mitigation & ZNE folding")
    p_mit.add_argument("--circuit", default=None, help="Path to OpenQASM file")
    p_mit.add_argument("--qasm", default=None, help="Inline OpenQASM string")

    args = parser.parse_args(argv)
    host = getattr(args, "host", None) or "127.0.0.1:50051"
    sample_qasm = 'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; h q[0]; cx q[0], q[3]; cx q[1], q[2];'

    if args.action == "submit":
        _cmd_submit(host, args.circuit)
    elif args.action == "queue":
        _cmd_queue(host, args.as_json)
    elif args.action == "top":
        _cmd_top(host, args.interval, args.once)
    elif args.action == "compile":
        _cmd_compile(args.circuit, args.budget, args.partition, args.as_json)
    elif args.action == "serve":
        _cmd_serve(args.listen, not args.no_worker)
    elif args.action == "benchmark":
        _cmd_benchmark(args.jobs, args.as_json)
    elif args.action == "doctor":
        _cmd_doctor(args.ping, args.as_json)
    elif args.action == "docs":
        if not show_docs(console, topic=args.topic, show_all=args.show_all):
            sys.exit(1)
    elif args.action == "live":
        _cmd_live(args.jobs)
    elif args.action == "scenarios":
        _banner()
        show_scenarios(console)
    elif args.action == "run-scenario":
        _banner()
        keys = list_scenario_keys() if args.run_all else ([args.name] if args.name else [])
        if not keys:
            err_console.print("[bold red]Specify a scenario key or --all.[/]")
            sys.exit(1)
        if not run_scenarios(console, keys):
            sys.exit(1)
    elif args.action == "test-qir":
        _banner()
        src = args.qasm or (_read_qasm(args.circuit) if args.circuit else sample_qasm)
        test_qir_pipeline(console, src)
    elif args.action == "test-agnostic":
        _banner()
        src = args.qasm or (_read_qasm(args.circuit) if args.circuit else sample_qasm)
        test_hardware_agnostic(console, src)
    elif args.action == "scaffold":
        _banner()
        try:
            if args.kind == "vendor":
                scaffold_vendor(
                    args.name,
                    topology=args.topology,
                    num_qubits=args.qubits,
                    root_dir=Path(args.out_dir),
                    console=console,
                )
            elif args.kind == "adapter":
                scaffold_adapter(
                    args.name,
                    source_type=args.source_type,
                    root_dir=Path(args.out_dir),
                    console=console,
                )
        except (ValueError, FileExistsError) as exc:
            err_console.print(f"[bold red]Scaffold error:[/] {exc}")
            sys.exit(1)
    elif args.action == "cancel":
        _cmd_cancel(host, args.job_id)
    elif args.action == "metrics":
        _cmd_metrics(host, args.as_json)
    elif args.action == "profile":
        src = args.qasm or (_read_qasm(args.circuit) if args.circuit else sample_qasm)
        _cmd_profile(src)
    elif args.action == "mitigate":
        src = args.qasm or (_read_qasm(args.circuit) if args.circuit else sample_qasm)
        _cmd_mitigate(src)


__all__ = ["main"]

if __name__ == "__main__":
    main()
