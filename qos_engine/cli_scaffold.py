"""Code scaffolders for adding custom hardware vendors and QIR frontend adapters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

_VALID_IDENT = re.compile(r"^[a-z][a-z0-9_]*$")


def _normalize_name(raw: str) -> Tuple[str, str]:
    snake = raw.strip().lower().replace("-", "_")
    if not _VALID_IDENT.match(snake):
        raise ValueError(
            f"Invalid identifier '{raw}'. Use lowercase letters, digits, and underscores "
            "(e.g. 'rigetti' or 'braket_qir')."
        )
    pascal = "".join(part.capitalize() for part in snake.split("_"))
    return snake, pascal


def scaffold_vendor(
    name: str,
    *,
    topology: str = "grid",
    num_qubits: int = 16,
    root_dir: Path | None = None,
    console: Console | None = None,
) -> Tuple[Path, Path]:
    """Generate a vendor QuantumBackend module and companion pytest file."""
    snake, pascal = _normalize_name(name)
    root = root_dir or Path.cwd()
    backend_path = root / "qos_engine" / "virtualizer" / "backends" / f"{snake}_backend.py"
    test_path = root / "tests" / "unit" / f"test_{snake}_backend.py"

    if backend_path.exists() or test_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing files for vendor '{snake}'.")

    backend_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    if topology == "all-to-all":
        cmap_expr = "CouplingMap.fully_connected(self._num_qubits)"
    elif topology == "linear":
        cmap_expr = (
            "CouplingMap.from_edges("
            "[(i, i + 1) for i in range(self._num_qubits - 1)] + "
            "[(i + 1, i) for i in range(self._num_qubits - 1)], "
            "num_qubits=self._num_qubits)"
        )
    else:
        cmap_expr = (
            "CouplingMap.from_edges("
            "[(i, i + 1) for i in range(self._num_qubits - 1)] + "
            "[(i + 1, i) for i in range(self._num_qubits - 1)], "
            "num_qubits=self._num_qubits)"
        )

    backend_src = f'''"""{pascal} QuantumBackend adapter for the QOS Hardware Abstraction Layer."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from qiskit import QuantumCircuit

from qos_engine.virtualizer.hal import (
    CalibrationData,
    CouplingMap,
    PhysicalCircuit,
    QuantumBackend,
)


class {pascal}Backend(QuantumBackend):
    """QOS HAL adapter for {pascal} quantum hardware.

    Requires an explicit ``executor`` callable or vendor ``client`` object so
    hardware execution never silently falls back to a mock simulator.
    """

    def __init__(
        self,
        backend_name: str = "{snake}_qpu",
        *,
        num_qubits: int = {num_qubits},
        client: Optional[Any] = None,
        executor: Optional[Callable[[PhysicalCircuit, int], Dict[str, int]]] = None,
    ) -> None:
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        if client is None and executor is None:
            raise RuntimeError("{pascal}Backend requires an explicit client or executor callable")
        self._backend_name = backend_name
        self._num_qubits = num_qubits
        self._client = client
        self._executor = executor

    def get_coupling_map(self) -> CouplingMap:
        """Return physical connectivity for {pascal}."""
        return {cmap_expr}

    def get_calibration_data(self) -> CalibrationData:
        """Return calibration snapshot in HAL units."""
        return CalibrationData(
            readout_errors=[0.01] * self._num_qubits,
            gate_errors=[0.015] * self._num_qubits,
            t1_times_us=[120.0] * self._num_qubits,
            t2_times_us=[90.0] * self._num_qubits,
            gate_durations_ns={{"rx": 50.0, "rz": 0.0, "cx": 300.0, "measure": 1000.0}},
            last_calibrated="vendor-spec",
        )

    def get_num_qubits(self) -> int:
        return self._num_qubits

    def get_backend_name(self) -> str:
        return self._backend_name

    def get_connectivity_type(self) -> str:
        return "{topology}"

    def transpile(self, logical_circuit: Any, optimization_level: int = 2) -> PhysicalCircuit:
        if not isinstance(logical_circuit, QuantumCircuit):
            raise TypeError("logical_circuit must be a qiskit.QuantumCircuit")
        if optimization_level not in (0, 1, 2, 3):
            raise ValueError("optimization_level must be in 0, 1, 2, or 3")
        instructions: List[Dict[str, Any]] = []
        for instr in logical_circuit.data:
            qubits = [logical_circuit.find_bit(q).index for q in instr.qubits]
            instructions.append({{
                "gate": str(instr.operation.name).lower(),
                "qubits": qubits,
                "params": [float(p) for p in getattr(instr.operation, "params", [])],
            }})
        return PhysicalCircuit(
            num_physical_qubits=self._num_qubits,
            instructions=instructions,
            logical_to_physical={{i: i for i in range(logical_circuit.num_qubits)}},
            backend_name=self._backend_name,
            depth=logical_circuit.depth(),
            swap_count=0,
            metadata={{"topology": "{topology}", "optimization_level": optimization_level}},
        )

    def execute(self, physical_circuit: PhysicalCircuit, shots: int = 1024) -> Dict[str, int]:
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        if self._executor is not None:
            return self._executor(physical_circuit, shots)
        raise RuntimeError("Implement remote client submission or pass an explicit executor callable")
'''

    test_src = f'''"""Generated contract tests for {pascal}Backend."""

import pytest

from qos_engine import QOSEngine
from qos_engine.virtualizer.backends.{snake}_backend import {pascal}Backend


def test_{snake}_backend_contract():
    with pytest.raises(RuntimeError):
        {pascal}Backend()

    backend = {pascal}Backend(executor=lambda phys, shots: {{"00": shots}})
    assert backend.get_connectivity_type() == "{topology}"
    res = QOSEngine(backend).execute(
        'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];',
        shots=32,
    )
    assert res.metadata["counts"] == {{"00": 32}}
'''

    backend_path.write_text(backend_src, encoding="utf-8")
    test_path.write_text(test_src, encoding="utf-8")

    if console is not None:
        tbl = Table(box=box.ROUNDED, border_style="green", title=f"Scaffolded Vendor Backend: {pascal}Backend")
        tbl.add_column("Artifact", style="bold white")
        tbl.add_column("Path", style="cyan")
        tbl.add_row("HAL Backend", str(backend_path))
        tbl.add_row("Unit Tests", str(test_path))
        console.print(tbl)
        console.print(Panel(
            f"[bold]Next steps:[/]\n"
            f"1. Customize [cyan]transpile()[/] / [cyan]execute()[/] in [white]{backend_path}[/].\n"
            f"2. Run [bold green]pytest -q {test_path}[/] to verify the HAL contract.",
            border_style="cyan",
            expand=False,
        ))
    return backend_path, test_path


def scaffold_adapter(
    name: str,
    *,
    source_type: str = "Circuit",
    root_dir: Path | None = None,
    console: Console | None = None,
) -> Tuple[Path, Path]:
    """Generate a frontend QIR adapter module and companion pytest file."""
    snake, pascal = _normalize_name(name)
    root = root_dir or Path.cwd()
    adapter_path = root / "qos_engine" / "frontend" / "adapters" / f"{snake}_adapter.py"
    test_path = root / "tests" / "unit" / "frontend" / f"test_{snake}_adapter.py"

    if adapter_path.exists() or test_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing files for adapter '{snake}'.")

    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    adapter_src = f'''"""Frontend adapter converting {pascal} {source_type} inputs into canonical Qernel dicts."""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

_{snake.upper()}_TO_QOS: Dict[str, str] = {{
    "h": "H",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "cx": "CX",
    "cnot": "CX",
    "cz": "CZ",
    "swap": "SWAP",
    "measure": "MEASURE",
}}


class {pascal}Adapter:
    """Convert a {pascal} ``{source_type}`` object into a vendor-neutral Qernel dict."""

    def convert(self, num_qubits: int, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Convert normalized instruction records into the QOS Qernel IR schema."""
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")

        gates: List[Dict[str, Any]] = []
        dependencies: List[Tuple[int, int]] = []
        seen_deps: Set[Tuple[int, int]] = set()
        last_on_qubit: Dict[int, int] = {{}}

        for gate_id, op in enumerate(operations):
            raw_name = str(op.get("name", "unknown")).lower()
            gate_type = _{snake.upper()}_TO_QOS.get(raw_name, "UNKNOWN")
            qubits = [int(q) for q in op.get("qubits", [])]
            if gate_type in {{"CX", "CZ"}} and len(qubits) >= 2:
                controls, targets = [qubits[0]], qubits[1:]
            else:
                controls, targets = [], qubits

            gates.append({{
                "gate_id": gate_id,
                "gate_type": gate_type,
                "target_qubits": targets,
                "control_qubits": controls,
                "params": [float(p) for p in op.get("params", [])],
            }})

            for q in qubits:
                prev = last_on_qubit.get(q)
                if prev is not None and (prev, gate_id) not in seen_deps:
                    dependencies.append((prev, gate_id))
                    seen_deps.add((prev, gate_id))
                last_on_qubit[q] = gate_id

        return {{
            "num_qubits": num_qubits,
            "num_clbits": sum(1 for g in gates if g["gate_type"] == "MEASURE"),
            "gates": gates,
            "dependencies": dependencies,
        }}
'''

    test_src = f'''"""Generated tests for {pascal}Adapter."""

from qos_engine.frontend.analyzer import Analyzer
from qos_engine.frontend.adapters.{snake}_adapter import {pascal}Adapter
from qos_engine.optimizer.passes import OptimizerPipeline


def test_{snake}_adapter_pipeline():
    raw = {pascal}Adapter().convert(
        2,
        [
            {{"name": "h", "qubits": [0]}},
            {{"name": "cx", "qubits": [0, 1]}},
        ],
    )
    analyzed = Analyzer().analyze(raw)
    optimized = OptimizerPipeline(optimization_budget=2).run(analyzed)
    assert optimized["num_qubits"] == 2
    assert optimized["entanglement_ratio"] == 0.5
'''

    adapter_path.write_text(adapter_src, encoding="utf-8")
    test_path.write_text(test_src, encoding="utf-8")

    if console is not None:
        tbl = Table(box=box.ROUNDED, border_style="green", title=f"Scaffolded Frontend Adapter: {pascal}Adapter")
        tbl.add_column("Artifact", style="bold white")
        tbl.add_column("Path", style="cyan")
        tbl.add_row("Frontend Adapter", str(adapter_path))
        tbl.add_row("Unit Tests", str(test_path))
        console.print(tbl)
        console.print(Panel(
            f"[bold]Next steps:[/]\n"
            f"1. Wire native {pascal} SDK parsing inside [white]{adapter_path}[/].\n"
            f"2. Run [bold green]pytest -q {test_path}[/] to validate Analyzer + Optimizer compatibility.",
            border_style="cyan",
            expand=False,
        ))
    return adapter_path, test_path
