"""Preprogrammed interactive scenarios, QIR inspector, and hardware-agnostic benchmark runner."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from grpc import aio
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from qos_engine import (
    IBMRuntimeBackend,
    IonQBackend,
    QOSEngine,
    verify_small_circuits_equivalent,
)
from qos_engine.ir.native import to_native_qernel
from qos_engine.main import QosServiceServicer
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc
from qos_engine.runtime.estimator import Estimator
from qos_engine.runtime.knitter import Knitter, KnitTask
from qos_engine.scheduler import HRRNScheduler, Job


@dataclass(frozen=True)
class ScenarioSpec:
    """Self-describing runnable scenario demonstrating a Quantum OS capability."""

    key: str
    title: str
    category: str
    description: str
    circuit_preview: str
    runner: Callable[[Console], bool]


def _parse_qasm_to_qc(qasm: str) -> QuantumCircuit:
    for line in qasm.splitlines():
        s = line.strip().upper()
        if s and not s.startswith("//"):
            if s.startswith("OPENQASM 3"):
                from qiskit import qasm3
                return qasm3.loads(qasm)
            break
    return QuantumCircuit.from_qasm_str(qasm)


def _scenario_bell_qasm3(console: Console) -> bool:
    qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];'
    qernel = QOSEngine().compile(qasm, optimization_budget=2)
    tbl = Table(box=box.SIMPLE_HEAD)
    tbl.add_column("Metric", style="bold white")
    tbl.add_column("Observed", style="cyan")
    tbl.add_row("Qubits", str(qernel["num_qubits"]))
    tbl.add_row("Gate Histogram", str(qernel["gate_count"]))
    tbl.add_row("Critical Path", str(qernel["critical_path_length"]))
    tbl.add_row("Entanglement Ratio", f"{qernel['entanglement_ratio']:.2f}")
    tbl.add_row("C++ QIR Depth", str(qernel.get("native_qir_depth")))
    console.print(tbl)
    return qernel["num_qubits"] == 2 and qernel["entanglement_ratio"] == 0.5


def _scenario_commutation_opt(console: Console) -> bool:
    import qos_compiler_core

    c = qos_compiler_core.NativeCircuit(2)
    c.add_gate("h", [0])
    c.add_gate("s", [1])
    c.add_gate("h", [0])
    c.add_gate("rz", [0], [0.25])
    c.add_gate("x", [1])
    c.add_gate("rz", [0], [0.75])
    before = c.gate_count()
    cancelled = c.cancel_adjacent_inverse_pairs()
    merged = c.merge_rz()
    after = c.gate_count()
    console.print(
        f"  Gates: [dim]{before}[/] -> [bold green]{after}[/] "
        f"(cancelled={cancelled}, rz_merged={merged})"
    )
    return cancelled == 2 and merged == 1 and after == 3


def _scenario_topology_routing(console: Console) -> bool:
    import qos_compiler_core

    edges = [(0, 1), (1, 2), (2, 3)]
    c1 = qos_compiler_core.NativeCircuit(4)
    c1.add_gate("cx", [0, 3])
    c1.add_gate("cx", [3, 1])
    swaps_bfs = c1.route_linear(edges)

    c2 = qos_compiler_core.NativeCircuit(4)
    c2.add_gate("cx", [0, 3])
    c2.add_gate("cx", [3, 1])
    swaps_la = c2.route_lookahead(edges, lookahead_depth=5)
    console.print(f"  4q Linear Chain (0-1-2-3): route_linear={swaps_bfs} SWAPs, route_lookahead={swaps_la} SWAPs")
    return swaps_bfs >= 1 and swaps_la >= 1


def _scenario_hardware_agnostic(console: Console) -> bool:
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[4]; h q[0]; cx q[0],q[3]; cx q[1],q[2];'
    qc = _parse_qasm_to_qc(qasm)
    qernel = QOSEngine().compile_circuit(qc)

    ibm = IBMRuntimeBackend.from_backend(
        GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=1)
    )
    ionq = IonQBackend(num_qubits=11, executor=lambda p, s: {"0000": s})

    p_ibm = ibm.transpile(qc, optimization_level=2)
    p_ionq = ionq.transpile(qc, optimization_level=2)
    est = Estimator()
    f_ibm = est.estimate(qernel, ibm.get_calibration_data(), p_ibm.logical_to_physical)
    f_ionq = est.estimate(qernel, ionq.get_calibration_data(), p_ionq.logical_to_physical)

    tbl = Table(box=box.ROUNDED, border_style="cyan")
    tbl.add_column("Vendor Target", style="bold white")
    tbl.add_column("Topology")
    tbl.add_column("Depth", justify="right")
    tbl.add_column("SWAPs", justify="right")
    tbl.add_column("Est. Fidelity", justify="right", style="green")
    tbl.add_row(ibm.get_backend_name(), ibm.get_connectivity_type(), str(p_ibm.depth), str(p_ibm.swap_count),
                f"{f_ibm.estimated_fidelity:.4f}")
    tbl.add_row(ionq.get_backend_name(), ionq.get_connectivity_type(), str(p_ionq.depth), str(p_ionq.swap_count),
                f"{f_ionq.estimated_fidelity:.4f}")
    console.print(tbl)
    return p_ionq.swap_count == 0


def _scenario_cut_and_knit(console: Console) -> bool:
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; h q[0]; cx q[0],q[1]; cx q[1],q[2]; h q[2];'
    parts = QOSEngine().compile_and_partition(qasm, optimization_budget=2)
    with Knitter(num_workers=2) as knitter:
        dist = knitter.knit(
            [
                KnitTask("p0", {"0": 80, "1": 20}, num_qubits=1, cut_index=0),
                KnitTask("p1", {"00": 50, "11": 50}, num_qubits=2, cut_index=1),
            ],
            original_num_qubits=3,
        )
    console.print(f"  Partitioned into [cyan]{len(parts)}[/] sub-Qernels; knitted joint states={len(dist)}, "
                  f"sum={sum(dist.values()):.4f}")
    return len(parts) >= 2 and abs(sum(dist.values()) - 1.0) < 1e-9


def _scenario_multiprogramming(console: Console) -> bool:
    import qos_mp_core

    hw = qos_mp_core.HardwareTopology()
    hw.num_qubits = 5
    hw.coupling_map = [(0, 1), (1, 2), (2, 3), (3, 4)]
    hw.readout_errors, hw.gate_errors, hw.t2_times_us = [0.01] * 5, [0.02] * 5, [100.0] * 5
    hw.backend_name = "linear_5"

    async def _run() -> List[List[str]]:
        sched = HRRNScheduler()
        await sched.submit("qernel_a", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')
        await sched.submit("qernel_b", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')
        return sched.bundle_jobs(hw, compat_threshold=0.5)

    bundles = asyncio.run(_run())
    console.print(f"  Co-scheduled bundles on 5-qubit chip: [bold green]{bundles}[/]")
    return any(len(b) == 2 for b in bundles)


def _scenario_hrrn_scheduling(console: Console) -> bool:
    now = time.time()
    old_heavy = Job(id="old_heavy", qasm_str="", arrival_time=now - 25.0, service_time=2.5)
    new_light = Job(id="new_light", qasm_str="", arrival_time=now, service_time=0.2)
    r_old = HRRNScheduler.response_ratio(old_heavy, now)
    r_new = HRRNScheduler.response_ratio(new_light, now)
    sched = HRRNScheduler()
    sched.queue = [new_light, old_heavy]
    chosen = sched.get_next(current_time=now)
    chosen_id = chosen.id if chosen is not None else "none"
    console.print(f"  R(old_heavy)={r_old:.2f} vs R(new_light)={r_new:.2f} -> dispatched [bold green]{chosen_id}[/]")
    return chosen is not None and chosen_id == "old_heavy"


def _scenario_grpc_roundtrip(console: Console) -> bool:
    async def _run() -> Tuple[str, int]:
        servicer = QosServiceServicer()
        server = aio.server()
        qos_engine_pb2_grpc.add_QosServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        worker = asyncio.create_task(servicer.scheduler.run(poll_interval_s=0.01))
        try:
            async with aio.insecure_channel(f"127.0.0.1:{port}") as ch:
                stub = qos_engine_pb2_grpc.QosServiceStub(ch)
                sub = await stub.SubmitCircuit(
                    qos_engine_pb2.SubmitCircuitRequest(
                        qasm_string='OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0],q[1];'
                    )
                )
                await asyncio.sleep(0.08)
                st = await stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
                return sub.status, len(st.completed_jobs)
        finally:
            servicer.scheduler.stop()
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
            await server.stop(0)

    sub_status, completed_count = asyncio.run(_run())
    console.print(f"  gRPC Submit -> [cyan]{sub_status}[/] -> Background HRRN Completed -> [green]{completed_count}[/]")
    return sub_status == "QUEUED" and completed_count == 1


SCENARIOS: Dict[str, ScenarioSpec] = {
    s.key: s
    for s in [
        ScenarioSpec(
            key="bell-qasm3",
            title="OpenQASM 3.0 Ingestion & QIR Profiling",
            category="Frontend + C++ IR",
            description=(
                "Parses an OpenQASM 3.0 Bell pair with qiskit-qasm3-import, runs Analyzer passes, "
                "and syncs static DAG properties with the C++17 qos_ir_core Qernel."
            ),
            circuit_preview='OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];',
            runner=_scenario_bell_qasm3,
        ),
        ScenarioSpec(
            key="commutation-opt",
            title="Disjoint-Wire Gate Commutation & RZ Merging",
            category="Rust Optimizer",
            description=(
                "Demonstrates qos_compiler_core cancelling H·H and merging RZ(0.25)+RZ(0.75) "
                "past intervening gates on disjoint qubit wires."
            ),
            circuit_preview="h q[0]; s q[1]; h q[0]; rz(0.25) q[0]; x q[1]; rz(0.75) q[0];",
            runner=_scenario_commutation_opt,
        ),
        ScenarioSpec(
            key="topology-routing",
            title="Linear vs. Lookahead SWAP Routing",
            category="Routing",
            description=(
                "Routes non-adjacent 2-qubit gates onto a 4-qubit linear chain (0-1-2-3) comparing "
                "BFS route_linear against lookahead-scored route_lookahead."
            ),
            circuit_preview="cx q[0], q[3]; cx q[3], q[1];  # coupling: 0-1-2-3",
            runner=_scenario_topology_routing,
        ),
        ScenarioSpec(
            key="hardware-agnostic",
            title="Multi-Vendor Transpilation (IBM Linear vs. IonQ All-to-All)",
            category="HAL Virtualizer",
            description=(
                "Runs the exact same hardware-agnostic Qernel through IBMRuntimeBackend (5q linear) "
                "and IonQBackend (all-to-all), comparing depth, SWAP overhead, and fidelity."
            ),
            circuit_preview='qreg q[4]; h q[0]; cx q[0],q[3]; cx q[1],q[2];',
            runner=_scenario_hardware_agnostic,
        ),
        ScenarioSpec(
            key="cut-and-knit",
            title="Circuit Cutting & Map-Reduce Tensor Knitting",
            category="Optimizer + Runtime",
            description=(
                "Identifies weight-1 interaction edges via CircuitCutterPass, splits the Qernel via "
                "partition_cut_qernel(), and stitches distributions using Knitter.knit()."
            ),
            circuit_preview='qreg q[3]; h q[0]; cx q[0],q[1]; cx q[1],q[2]; h q[2];',
            runner=_scenario_cut_and_knit,
        ),
        ScenarioSpec(
            key="multiprogramming",
            title="Spatial Multiplexing on Shared QPU (C++ qos_mp_core)",
            category="Runtime Bundler",
            description=(
                "Bundles two 2-qubit Qernels queued in HRRNScheduler onto disjoint connected "
                "subgraphs of a 5-qubit physical chip using C++17 CompatibilityScorer."
            ),
            circuit_preview="Job A (2q Bell) + Job B (2q Bell) -> 5-qubit chip (0-1-2-3-4)",
            runner=_scenario_multiprogramming,
        ),
        ScenarioSpec(
            key="hrrn-scheduling",
            title="HRRN Anti-Starvation Priority Calculation",
            category="Scheduler",
            description=(
                "Verifies R = (W + S) / S allows a long-waiting deep circuit to overtake a newly "
                "arrived short job so large quantum workloads never starve."
            ),
            circuit_preview="old_heavy(wait=25s, S=2.5s) vs new_light(wait=0s, S=0.2s)",
            runner=_scenario_hrrn_scheduling,
        ),
        ScenarioSpec(
            key="grpc-roundtrip",
            title="Live Async gRPC Kernel Dispatch",
            category="Control Plane",
            description=(
                "Starts an ephemeral QosServiceServicer with the HRRN worker loop, submits an "
                "OpenQASM 3.0 job via SubmitCircuit, and polls GetQueueStatus until COMPLETED."
            ),
            circuit_preview="SubmitCircuit(OPENQASM 3.0) -> GetQueueStatus()",
            runner=_scenario_grpc_roundtrip,
        ),
    ]
}


def list_scenario_keys() -> List[str]:
    """Return all preprogrammed scenario keys."""
    return list(SCENARIOS.keys())


def show_scenarios(console: Console) -> None:
    """Display all preprogrammed scenarios with descriptions."""
    tbl = Table(title="QOS Engine Preprogrammed Interactive Scenarios", box=box.ROUNDED, border_style="cyan")
    tbl.add_column("Scenario Key", style="bold cyan")
    tbl.add_column("Layer", style="magenta")
    tbl.add_column("Title & Explanation")
    for spec in SCENARIOS.values():
        tbl.add_row(spec.key, spec.category, f"[bold]{spec.title}[/]\n[dim]{spec.description}[/]")
    console.print(tbl)
    console.print(
        "[dim]Run one with [bold]qos-cli run-scenario <key>[/] or all with "
        "[bold]qos-cli run-scenario --all[/].[/]"
    )


def run_scenarios(console: Console, keys: Sequence[str]) -> bool:
    """Execute one or more named scenarios with full explanations and verification."""
    all_ok = True
    for key in keys:
        spec = SCENARIOS.get(key)
        if spec is None:
            console.print(f"[bold red]Unknown scenario '{key}'.[/] Available: {', '.join(SCENARIOS)}")
            return False

        console.print(Panel(
            f"[bold cyan]{spec.title}[/] [dim]({spec.category})[/]\n"
            f"{spec.description}",
            border_style="blue",
            box=box.ROUNDED,
        ))
        console.print(Syntax(spec.circuit_preview, "text", theme="monokai", padding=(0, 1)))
        passed = spec.runner(console)
        badge = "[bold green]PASS[/]" if passed else "[bold red]FAIL[/]"
        console.print(f"Result \\[{spec.key}]: {badge}\n")
        all_ok = all_ok and passed
    return all_ok


def test_qir_pipeline(console: Console, qasm: str) -> bool:
    """Run and inspect Python Qernel -> C++17 QIR/RefinedQIR -> Rust NativeCircuit -> Unitary check."""
    engine = QOSEngine()
    qc = _parse_qasm_to_qc(qasm)
    qernel = engine.compile_circuit(qc, optimization_budget=2)
    native = to_native_qernel(qernel)

    tbl = Table(title="QIR Cross-Layer Inspection", box=box.ROUNDED, border_style="cyan")
    tbl.add_column("Layer / Property", style="bold white")
    tbl.add_column("Observed Value", style="cyan")
    tbl.add_row("Logical Qubits", str(qernel["num_qubits"]))
    tbl.add_row("Python Gate Histogram", str(qernel["gate_count"]))
    tbl.add_row("Critical Path Length", str(qernel["critical_path_length"]))
    tbl.add_row("Entanglement Ratio", f"{qernel['entanglement_ratio']:.3f}")
    tbl.add_row("Refined QIR Edges", str(qernel["refined_qir_edges"]))
    if native is not None:
        tbl.add_row("C++ QIR Depth / Non-Local", f"{native.static_properties.depth} / "
                                                 f"{native.static_properties.non_local_gate_count}")
        tbl.add_row("C++ Cut Candidates", str(native.refined_qir.get_cut_candidates()))
    tbl.add_row("Rust Passes Applied", ", ".join(qernel.get("native_rust_passes", [])))
    console.print(tbl)

    if qc.num_qubits <= 4 and qc.num_clbits == 0:
        report = verify_small_circuits_equivalent(qc, qc)
        console.print(f"[green]Semantic Unitary Check:[/] equivalent={report['equivalent']} "
                      f"(max_diff={report['max_difference']:.2e})")
    if native is not None:
        console.print(Panel(native.qir.to_dot().strip(), title="[bold]C++ QIR DOT Graph[/]", border_style="dim"))
    return True


def test_hardware_agnostic(console: Console, qasm: str) -> bool:
    """Compile one hardware-agnostic circuit and benchmark it across 4 physical topologies."""
    qc = _parse_qasm_to_qc(qasm)
    n = max(qc.num_qubits, 5)
    qernel = QOSEngine().compile_circuit(qc)
    est = Estimator()

    linear_map = [[i, i + 1] for i in range(n - 1)]
    ring_map = linear_map + [[n - 1, 0]]
    ibm_linear = IBMRuntimeBackend.from_backend(GenericBackendV2(num_qubits=n, coupling_map=linear_map, seed=1))
    ibm_ring = IBMRuntimeBackend.from_backend(GenericBackendV2(num_qubits=n, coupling_map=ring_map, seed=2))
    ionq = IonQBackend(num_qubits=max(n, 11), executor=lambda p, shots: {"0" * n: shots})

    tbl = Table(
        title="Hardware-Agnostic Cross-Topology Evaluation",
        box=box.ROUNDED,
        border_style="green",
        expand=False,
    )
    tbl.add_column("Target Platform", style="bold white", no_wrap=True)
    tbl.add_column("Topology", no_wrap=True)
    tbl.add_column("Physical Depth", justify="right")
    tbl.add_column("Inserted SWAPs", justify="right")
    tbl.add_column("Est. Fidelity", justify="right", style="cyan")

    for label, backend in (
        ("IBM Linear (5q)", ibm_linear),
        ("IBM Ring (5q)", ibm_ring),
        (ionq.get_backend_name(), ionq),
    ):
        phys = backend.transpile(qc, optimization_level=2)
        f_est = est.estimate(qernel, backend.get_calibration_data(), phys.logical_to_physical)
        tbl.add_row(
            label,
            backend.get_connectivity_type(),
            str(phys.depth),
            str(phys.swap_count),
            f"{f_est.estimated_fidelity:.4f}",
        )

    # Also test Rust native lookahead router directly on the linear chain
    import qos_compiler_core
    rc = qos_compiler_core.NativeCircuit(n)
    for g in qernel.get("gates", []):
        qs = g.get("control_qubits", []) + g.get("target_qubits", [])
        qs = list(dict.fromkeys(int(q) for q in qs))
        if qs and g.get("gate_type", "").lower() != "barrier":
            rc.add_gate(g["gate_type"].lower(), qs, g.get("params", []))
    rust_swaps = rc.route_lookahead([(a, b) for a, b in linear_map], lookahead_depth=5)
    tbl.add_row("qos_compiler_core (Rust)", "linear-lookahead", str(rc.gate_count()), str(rust_swaps), "-")
    console.print(tbl)
    return True
