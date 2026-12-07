"""IonQ trapped-ion QuantumBackend adapter for the QOS Hardware Abstraction Layer.

Provides vendor-neutral transpilation onto an all-to-all trapped-ion topology
(zero routing SWAPs required) and explicit hardware/executor dispatch.
"""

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


class IonQBackend(QuantumBackend):
    """QOS HAL adapter for IonQ all-to-all trapped-ion QPUs.

    Requires either an explicit ``executor`` callable (for custom hardware/SDK
    clients) or an IonQ API key (``api_key`` or ``IONQ_API_KEY`` environment
    variable).  Never falls back to an implicit local fake simulator.
    """

    def __init__(
        self,
        backend_name: str = "ionq_aria_1",
        *,
        num_qubits: int = 25,
        api_key: Optional[str] = None,
        executor: Optional[Callable[[PhysicalCircuit, int], Dict[str, int]]] = None,
        single_qubit_error: float = 0.0003,
        two_qubit_error: float = 0.004,
        readout_error: float = 0.003,
        t1_us: float = 10_000_000.0,
        t2_us: float = 1_000_000.0,
    ) -> None:
        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        resolved_key = api_key or os.environ.get("IONQ_API_KEY")
        if executor is None and not resolved_key:
            raise RuntimeError(
                "IonQBackend requires an explicit executor callable or IONQ_API_KEY"
            )

        self._backend_name = backend_name
        self._num_qubits = num_qubits
        self._api_key = resolved_key
        self._executor = executor
        self._readout_error = readout_error
        self._two_qubit_error = two_qubit_error
        self._single_qubit_error = single_qubit_error
        self._t1_us = t1_us
        self._t2_us = t2_us

    def get_coupling_map(self) -> CouplingMap:
        """Return an all-to-all coupling map for trapped-ion connectivity."""
        return CouplingMap.fully_connected(self._num_qubits)

    def get_calibration_data(self) -> CalibrationData:
        """Return trapped-ion calibration metrics in HAL units."""
        return CalibrationData(
            readout_errors=[self._readout_error] * self._num_qubits,
            gate_errors=[self._two_qubit_error] * self._num_qubits,
            t1_times_us=[self._t1_us] * self._num_qubits,
            t2_times_us=[self._t2_us] * self._num_qubits,
            gate_durations_ns={
                "rx": 135_000.0,
                "ry": 135_000.0,
                "rz": 0.0,
                "h": 135_000.0,
                "x": 135_000.0,
                "cx": 600_000.0,
                "measure": 200_000.0,
            },
            last_calibrated="ionq-static-spec",
        )

    def get_num_qubits(self) -> int:
        """Return total addressable trapped-ion qubits."""
        return self._num_qubits

    def get_backend_name(self) -> str:
        """Return the canonical IonQ target name."""
        return self._backend_name

    def get_connectivity_type(self) -> str:
        """Return ``'all-to-all'`` connectivity."""
        return "all-to-all"

    def transpile(self, logical_circuit: Any, optimization_level: int = 2) -> PhysicalCircuit:
        """Map a Qiskit circuit onto IonQ's all-to-all topology with 0 SWAPs."""
        if not isinstance(logical_circuit, QuantumCircuit):
            raise TypeError("logical_circuit must be a qiskit.QuantumCircuit")
        if optimization_level not in (0, 1, 2, 3):
            raise ValueError("optimization_level must be in 0, 1, 2, or 3")
        if logical_circuit.num_qubits > self._num_qubits:
            raise ValueError(
                f"Circuit requires {logical_circuit.num_qubits} qubits, "
                f"exceeding {self._backend_name} capacity ({self._num_qubits})"
            )

        instructions: List[Dict[str, Any]] = []
        for instr in logical_circuit.data:
            qubits = [logical_circuit.find_bit(q).index for q in instr.qubits]
            instructions.append({
                "gate": str(instr.operation.name).lower(),
                "qubits": qubits,
                "params": [float(p) for p in getattr(instr.operation, "params", [])],
            })

        layout = {i: i for i in range(logical_circuit.num_qubits)}
        return PhysicalCircuit(
            num_physical_qubits=self._num_qubits,
            instructions=instructions,
            logical_to_physical=layout,
            backend_name=self._backend_name,
            depth=logical_circuit.depth(),
            swap_count=0,
            metadata={"topology": "all-to-all", "optimization_level": optimization_level},
        )

    def execute(self, physical_circuit: PhysicalCircuit, shots: int = 1024) -> Dict[str, int]:
        """Execute a compiled PhysicalCircuit through the configured IonQ executor."""
        if shots <= 0:
            raise ValueError("shots must be a positive integer")
        if self._executor is not None:
            return self._executor(physical_circuit, shots)
        raise RuntimeError(
            "Remote IonQ HTTP submission requires supplying an explicit executor client"
        )
