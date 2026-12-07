"""Amazon Braket HAL backend supporting OpenQASM 3.0 serialization and explicit executor dispatch."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

from qiskit import QuantumCircuit

from qos_engine.virtualizer.hal import (
    CalibrationData,
    CouplingMap,
    PhysicalCircuit,
    QuantumBackend,
)


class BraketBackend(QuantumBackend):
    """QOS HAL adapter targeting Amazon Braket QPUs (IonQ, Rigetti, IQM).

    Enforces an explicit ``executor`` callable or ``AWS_DEFAULT_REGION`` /
    ``BRAKET_DEVICE_ARN`` configuration with an explicit ``client``.
    """

    def __init__(
        self,
        backend_name: str = "braket_rigetti_ankaa",
        *,
        device_arn: Optional[str] = None,
        num_qubits: int = 20,
        connectivity: str = "grid",
        executor: Optional[Callable[[PhysicalCircuit, int], Dict[str, int]]] = None,
        client: Optional[Any] = None,
    ) -> None:
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        resolved_arn = device_arn or os.environ.get("BRAKET_DEVICE_ARN")
        if executor is None and client is None and not resolved_arn:
            raise RuntimeError(
                "BraketBackend requires an explicit executor callable, boto3/braket client, or device_arn"
            )

        self._backend_name = backend_name
        self._device_arn = resolved_arn or f"arn:aws:braket:::device/qpu/{backend_name}"
        self._num_qubits = num_qubits
        self._connectivity = connectivity
        self._executor = executor
        self._client = client

    def get_coupling_map(self) -> CouplingMap:
        """Return connectivity matching the declared Braket device topology."""
        if self._connectivity == "all-to-all":
            return CouplingMap.fully_connected(self._num_qubits)
        edges = []
        if self._connectivity == "grid":
            cols = max(2, int(self._num_qubits ** 0.5))
            for q in range(self._num_qubits):
                if (q % cols) + 1 < cols and q + 1 < self._num_qubits:
                    edges.extend([(q, q + 1), (q + 1, q)])
                if q + cols < self._num_qubits:
                    edges.extend([(q, q + cols), (q + cols, q)])
        else:
            for q in range(self._num_qubits - 1):
                edges.extend([(q, q + 1), (q + 1, q)])
        return CouplingMap.from_edges(edges, num_qubits=self._num_qubits)

    def get_calibration_data(self) -> CalibrationData:
        """Return static calibration defaults in HAL units."""
        return CalibrationData(
            readout_errors=[0.012] * self._num_qubits,
            gate_errors=[0.01] * self._num_qubits,
            t1_times_us=[90.0] * self._num_qubits,
            t2_times_us=[75.0] * self._num_qubits,
            gate_durations_ns={"rx": 40.0, "ry": 40.0, "rz": 0.0, "cx": 200.0, "measure": 800.0},
            last_calibrated="braket-spec",
        )

    def get_num_qubits(self) -> int:
        return self._num_qubits

    def get_backend_name(self) -> str:
        return self._backend_name

    def get_connectivity_type(self) -> str:
        return self._connectivity

    def transpile(self, logical_circuit: Any, optimization_level: int = 2) -> PhysicalCircuit:
        if not isinstance(logical_circuit, QuantumCircuit):
            raise TypeError("logical_circuit must be a qiskit.QuantumCircuit")
        if logical_circuit.num_qubits > self._num_qubits:
            raise ValueError(
                f"Circuit requires {logical_circuit.num_qubits} qubits, exceeding {self._num_qubits}"
            )

        instructions: List[Dict[str, Any]] = []
        for instr in logical_circuit.data:
            qubits = [logical_circuit.find_bit(q).index for q in instr.qubits]
            instructions.append({
                "gate": str(instr.operation.name).lower(),
                "qubits": qubits,
                "params": [float(p) for p in getattr(instr.operation, "params", [])],
            })

        return PhysicalCircuit(
            num_physical_qubits=self._num_qubits,
            instructions=instructions,
            logical_to_physical={i: i for i in range(logical_circuit.num_qubits)},
            backend_name=self._backend_name,
            depth=logical_circuit.depth(),
            swap_count=0,
            metadata={"device_arn": self._device_arn, "optimization_level": optimization_level},
        )

    @staticmethod
    def to_braket_qasm3(physical_circuit: PhysicalCircuit) -> str:
        """Export a PhysicalCircuit as an Amazon Braket-compatible OpenQASM 3.0 string."""
        lines = ["OPENQASM 3.0;", f"qubit[{physical_circuit.num_physical_qubits}] q;"]
        meas_idx = 0
        meas_lines: List[str] = []
        for instr in physical_circuit.instructions:
            g = instr["gate"].lower()
            qs = instr["qubits"]
            ps = instr.get("params", [])
            if g == "measure":
                for q in qs:
                    meas_lines.append(f"c[{meas_idx}] = measure q[{q}];")
                    meas_idx += 1
            elif g == "barrier":
                continue
            elif ps:
                p_str = ", ".join(f"{p:.8g}" for p in ps)
                q_str = ", ".join(f"q[{q}]" for q in qs)
                lines.append(f"{g}({p_str}) {q_str};")
            else:
                q_str = ", ".join(f"q[{q}]" for q in qs)
                lines.append(f"{g} {q_str};")
        if meas_lines:
            lines.insert(2, f"bit[{meas_idx}] c;")
            lines.extend(meas_lines)
        return "\n".join(lines)

    def execute(self, physical_circuit: PhysicalCircuit, shots: int = 1024) -> Dict[str, int]:
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        if self._executor is not None:
            return self._executor(physical_circuit, shots)
        raise RuntimeError("Remote Braket submission requires supplying an explicit executor or SDK task runner")
