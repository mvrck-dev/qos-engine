"""Rich in-terminal technical documentation browser for ``qos-cli docs``."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table


def _code(src: str, lang: str = "python") -> Syntax:
    return Syntax(src.strip("\n"), lang, theme="monokai", line_numbers=False, padding=(0, 1))


def _render_overview(console: Console) -> None:
    console.print(Panel(
        "[bold white]QOS Engine Architecture Overview[/]\n\n"
        "Classical OS time-slicing fails on QPUs due to the [bold cyan]No-Cloning Theorem[/] "
        "and rapid physical decoherence (microsecond T1/T2). QOS bridges compilation and "
        "kernel scheduling through a vendor-neutral [bold green]Qernel[/] IR:\n\n"
        "  [cyan]OpenQASM 2/3, Qiskit, PennyLane, Cirq[/]\n"
        "     └──▶ [bold]Frontend Adapters + Analyzer[/] (DAG, Critical Path, Hotspots, RefinedQIR)\n"
        "            └──▶ [bold]OptimizerPipeline[/] (DAG Cancel, Rust Peephole, FrozenQubits, Cuts)\n"
        "                   └──▶ [bold]Virtualizer / HAL[/] (IBMRuntimeBackend, IonQBackend, TopologyRouter)\n"
        "                          └──▶ [bold]Runtime Kernel[/] (Estimator, HRRN/Eq.1, MultiProgrammer, Knitter)",
        title="[bold cyan]1. Overview & Architecture[/]",
        border_style="cyan",
        box=box.ROUNDED,
    ))


def _render_frontend(console: Console) -> None:
    tbl = Table(title="Frontend Adapters & Analyzer Passes", box=box.ROUNDED, border_style="blue")
    tbl.add_column("Component", style="bold white")
    tbl.add_column("Input / Output", style="cyan")
    tbl.add_column("Purpose")
    tbl.add_row(
        "OpenQASMAdapter", "OpenQASM 2/3 -> Qernel",
        "Parses QASM strings/files via qiskit.qasm2 / qiskit.qasm3.",
    )
    tbl.add_row(
        "QiskitAdapter", "QuantumCircuit -> Qernel",
        "Extracts topological DAG and splits control/target qubits.",
    )
    tbl.add_row("PennyLaneAdapter", "QuantumTape -> Qernel", "Optional lazy adapter mapping PennyLane ops.")
    tbl.add_row(
        "CirqAdapter", "cirq.Circuit -> Qernel",
        "Optional lazy adapter converting Cirq moments and operations.",
    )
    tbl.add_row(
        "Analyzer", "Qernel -> Enriched",
        "HotspotGatePass, EntanglementRatioPass, CriticalPathPass, RefinedQIRPass.",
    )
    console.print(tbl)


def _render_ir(console: Console) -> None:
    console.print(Panel(
        "[bold]C++17 Native IR Core (qos_ir_core)[/]\n"
        "• [cyan]QIR[/]: Gate-level DAG G=(V,E) with Kahn topological layers, critical path & DOT export.\n"
        "• [cyan]RefinedQIR[/]: Undirected weighted qubit-interaction graph (weight=1 -> cut candidates).\n"
        "• [cyan]Qernel[/]: StaticProperties (size, depth, entanglement_ratio) + nullable DynamicProperties.\n"
        "• [cyan]to_native_qernel(qernel)[/]: Bridges Python Qernel dict -> C++ Qernel (called by QOSEngine).",
        title="[bold cyan]2. Canonical & Native IR[/]",
        border_style="cyan",
    ))
    console.print(_code("""
from qos_engine import QOSEngine
from qos_engine.ir.native import to_native_qernel

qernel = QOSEngine().compile('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0],q[1];')
native = to_native_qernel(qernel)
print(native.static_properties)
print(native.qir.to_dot())
"""))


def _render_optimizer(console: Console) -> None:
    console.print(Panel(
        "[bold]4-Stage Middle-End Pipeline (OptimizerPipeline)[/]\n"
        "1. [cyan]GateCancellationPass[/]: DAG-level self-inverse & S/S_DG, T/T_DG elimination.\n"
        "2. [cyan]NativeRustOptimizationPass[/] ([bold]qos_compiler_core[/]): Qubit-wire commuting barrier\n"
        "   removal, inverse cancellation, and RZ angle merging across disjoint wires.\n"
        "3. [cyan]FrozenQubitsPass[/]: Removes high-degree hotspot qubits (> threshold) within budget.\n"
        "4. [cyan]CircuitCutterPass + partition_cut_qernel()[/]: Marks weight-1 cuts and splits sub-Qernels.",
        title="[bold yellow]3. Middle-End Optimizer & Rust Core[/]",
        border_style="yellow",
    ))
    console.print(_code("""
import qos_compiler_core

c = qos_compiler_core.NativeCircuit(4)
c.add_gate("rz", [0], [0.25])
c.add_gate("x", [1])                 # Disjoint qubit: RZ commutes past X!
c.add_gate("rz", [0], [0.50])
c.add_gate("cx", [0, 3])
print("Merged RZ:", c.merge_rz())
print("Lookahead SWAPs:", c.route_lookahead([(0,1),(1,2),(2,3)], lookahead_depth=5))
"""))


def _render_hal(console: Console) -> None:
    tbl = Table(title="HAL & Concrete Backends", box=box.ROUNDED, border_style="cyan")
    tbl.add_column("Class", style="bold white")
    tbl.add_column("Topology", style="cyan")
    tbl.add_column("Contract")
    tbl.add_row(
        "QuantumBackend", "linear/grid/heavy-hex/all-to-all",
        "Vendor-neutral HAL boundary (CouplingMap, CalibrationData, PhysicalCircuit).",
    )
    tbl.add_row(
        "IBMRuntimeBackend", "heavy-hex / linear / custom",
        "Requires QiskitRuntimeService or BackendV2; runs SamplerV2 + preset pass manager.",
    )
    tbl.add_row(
        "IonQBackend", "all-to-all (0 SWAPs)",
        "Requires explicit executor callable or IONQ_API_KEY; zero-SWAP trapped-ion transpiler.",
    )
    tbl.add_row(
        "TopologyRouter", "Explicit Qiskit target",
        "Raises ValueError if backend=None (never falls back to fake providers).",
    )
    console.print(tbl)


def _render_runtime(console: Console) -> None:
    console.print(Panel(
        "[bold]Runtime Formulas & Components[/]\n"
        "• [cyan]Estimator[/]:  F_total = clamp(F_readout * F_gate * F_decoherence, 0, 1)\n"
        "• [cyan]HRRNPolicy[/]: R = (W + S) / S   (prevents starvation on long quantum circuits)\n"
        "• [cyan]FormulaPolicy[/]: Score = c*(f2-f1)/f1 - (1-c)*(t2-t1)/t1 + beta*(u2-u1)/u1\n"
        "• [cyan]MultiProgrammer (qos_mp_core)[/]: qc = alpha*u_eff + beta*ER_b + gamma*PA_b (threshold=0.6)\n"
        "• [cyan]Knitter[/]: unbundle() slices multiplexed bitstrings; knit() runs ProcessPoolExecutor tensor product.",
        title="[bold green]4. Runtime Kernel & Mathematical Models[/]",
        border_style="green",
    ))


def _render_grpc(console: Console) -> None:
    console.print(Panel(
        "[bold]gRPC Service (qos_engine.proto) & CLI Operations[/]\n"
        "  • [cyan]qos-cli serve[/]       Start async gRPC daemon + HRRN scheduler worker (:50051)\n"
        "  • [cyan]qos-cli submit[/]      Submit OpenQASM 2.0/3.0 file via SubmitCircuit RPC\n"
        "  • [cyan]qos-cli queue[/]       Inspect Pending & Completed jobs via GetQueueStatus RPC\n"
        "  • [cyan]qos-cli top[/]         Live auto-refreshing queue monitor (like htop)\n"
        "  • [cyan]qos-cli live[/]        Interactive live operational walkthrough across all layers\n"
        "  • [cyan]qos-cli compile[/]     Compile QASM locally (--partition, --json)\n"
        "  • [cyan]qos-cli benchmark[/]   Compare FCFS vs HRRN wait times & linear routing SWAPs\n"
        "  • [cyan]qos-cli doctor[/]      Verify Python, Qiskit, gRPC, and C++/Rust native extensions",
        title="[bold magenta]5. gRPC Control Plane & CLI Reference[/]",
        border_style="magenta",
    ))


def _render_api(console: Console) -> None:
    console.print(Panel("[bold]Quick Python Library Integration[/]", border_style="cyan", box=box.ROUNDED))
    console.print(_code("""
from qiskit.providers.fake_provider import GenericBackendV2
from qos_engine import IBMRuntimeBackend, IonQBackend, QOSEngine, verify_small_circuits_equivalent

# 1. Compile OpenQASM 3.0 into Qernel IR
qasm = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
qernel = QOSEngine().compile(qasm, optimization_budget=2)

# 2. Multi-vendor HAL transpilation (IBM linear vs IonQ all-to-all)
ibm = IBMRuntimeBackend.from_backend(GenericBackendV2(num_qubits=5, coupling_map=[[0,1],[1,2],[2,3],[3,4]]))
ionq = IonQBackend(executor=lambda phys, shots: {"00": shots // 2, "11": shots - shots // 2})
res = QOSEngine(ionq).execute(qasm, shots=512)
print(res.physical_circuit.swap_count, res.fidelity_estimate.estimated_fidelity, res.metadata["counts"])
"""))


TOPICS: Dict[str, Tuple[str, Callable[[Console], None]]] = {
    "overview": ("System architecture, No-Cloning motivation, and layer flow", _render_overview),
    "frontend": ("OpenQASM 2/3, Qiskit, PennyLane, Cirq adapters & Analyzer", _render_frontend),
    "ir": ("Canonical Qernel schema & C++17 qos_ir_core (QIR / RefinedQIR)", _render_ir),
    "optimizer": ("DAG cancellation, Rust qos_compiler_core & circuit cutting", _render_optimizer),
    "hal": ("QuantumBackend contract, IBMRuntimeBackend, IonQBackend, TopologyRouter", _render_hal),
    "runtime": ("Estimator, HRRN/FormulaPolicy, C++ MultiProgrammer, Knitter", _render_runtime),
    "grpc": ("Protocol Buffers RPCs and full qos-cli command reference", _render_grpc),
    "api": ("End-to-end Python SDK usage snippet", _render_api),
}


def show_docs(console: Console, topic: str | None = None, show_all: bool = False) -> bool:
    """Render built-in manual topics in the terminal. Returns False if topic is unknown."""
    if show_all:
        for _, renderer in TOPICS.values():
            renderer(console)
        return True

    if topic is None:
        tbl = Table(title="QOS Engine Built-in Reference Topics", box=box.ROUNDED, border_style="cyan")
        tbl.add_column("Topic", style="bold cyan")
        tbl.add_column("Description")
        tbl.add_column("Command", style="dim")
        for key, (desc, _) in TOPICS.items():
            tbl.add_row(key, desc, f"qos-cli docs {key}")
        console.print(tbl)
        console.print("[dim]Tip: run [bold]qos-cli docs --all[/] to print the entire CLI handbook.[/]")
        return True

    key = topic.lower().strip()
    if key not in TOPICS:
        console.print(f"[bold red]Unknown docs topic '{topic}'.[/] Available: {', '.join(TOPICS)}")
        return False

    _, renderer = TOPICS[key]
    renderer(console)
    return True


def list_topics() -> List[str]:
    """Return available documentation topic keys."""
    return list(TOPICS.keys())
