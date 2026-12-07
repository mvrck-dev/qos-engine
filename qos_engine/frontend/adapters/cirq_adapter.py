"""Optional Cirq frontend adapter converting Cirq circuits into canonical Qernel dicts."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Set, Tuple

logger = logging.getLogger(__name__)

_CIRQ_TO_QOS: Dict[str, str] = {
    "H": "H",
    "X": "X",
    "Y": "Y",
    "Z": "Z",
    "S": "S",
    "T": "T",
    "Rx": "RX",
    "Ry": "RY",
    "Rz": "RZ",
    "CNOT": "CX",
    "CX": "CX",
    "CZ": "CZ",
    "TOFFOLI": "CCX",
    "CCX": "CCX",
    "SWAP": "SWAP",
    "MeasurementGate": "MEASURE",
    "ResetChannel": "RESET",
}


class CirqAdapter:
    """Convert a ``cirq.Circuit`` (or compatible moment/op object) into a Qernel dict."""

    def __init__(self) -> None:
        self._cirq: Any = None
        self._available = False
        try:
            import cirq  # type: ignore[import]

            self._cirq = cirq
            self._available = True
        except ImportError:
            logger.info("CirqAdapter: cirq not installed; install with 'pip install cirq-core'")

    def is_available(self) -> bool:
        """Return True if ``cirq`` is importable in the environment."""
        return self._available

    def convert(self, circuit: Any) -> Dict[str, Any]:
        """Convert a Cirq Circuit into a canonical vendor-neutral Qernel dictionary."""
        if not self._available:
            raise RuntimeError("CirqAdapter: cirq is not installed")
        if self._cirq is not None and hasattr(self._cirq, "Circuit"):
            if not isinstance(circuit, self._cirq.Circuit):
                raise TypeError(f"Expected cirq.Circuit, got {type(circuit).__name__!r}")

        qubits = sorted(circuit.all_qubits(), key=str)
        qubit_to_idx: Dict[Any, int] = {q: i for i, q in enumerate(qubits)}

        gates: List[Dict[str, Any]] = []
        dependencies: List[Tuple[int, int]] = []
        seen_deps: Set[Tuple[int, int]] = set()
        last_on_qubit: Dict[int, int] = {}
        num_clbits = 0
        gate_id = 0

        for op in circuit.all_operations():
            op_name = self._normalize_op_name(op)
            q_indices = [qubit_to_idx[q] for q in op.qubits]
            if op_name == "MEASURE":
                num_clbits += len(q_indices)

            if op_name in {"CX", "CZ"} and len(q_indices) >= 2:
                controls, targets = [q_indices[0]], q_indices[1:]
            elif op_name == "CCX" and len(q_indices) >= 3:
                controls, targets = q_indices[:2], q_indices[2:]
            else:
                controls, targets = [], q_indices

            params = self._extract_params(op)
            gates.append({
                "gate_id": gate_id,
                "gate_type": op_name,
                "target_qubits": targets,
                "control_qubits": controls,
                "params": params,
            })

            for qi in q_indices:
                prev = last_on_qubit.get(qi)
                if prev is not None and (prev, gate_id) not in seen_deps:
                    dependencies.append((prev, gate_id))
                    seen_deps.add((prev, gate_id))
                last_on_qubit[qi] = gate_id
            gate_id += 1

        return {
            "num_qubits": len(qubits),
            "num_clbits": num_clbits,
            "gates": gates,
            "dependencies": dependencies,
        }

    @staticmethod
    def _normalize_op_name(op: Any) -> str:
        gate = getattr(op, "gate", op)
        cls_name = gate.__class__.__name__
        raw = str(gate).split("(")[0].strip()
        return _CIRQ_TO_QOS.get(cls_name) or _CIRQ_TO_QOS.get(raw) or "UNKNOWN"

    @staticmethod
    def _extract_params(op: Any) -> List[float]:
        gate = getattr(op, "gate", op)
        for attr in ("rads", "exponent"):
            val = getattr(gate, attr, None)
            if isinstance(val, (int, float)):
                return [float(val)]
        return []
