"""
qos_engine/frontend/adapters/qiskit_adapter.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Converts a Qiskit :class:`~qiskit.QuantumCircuit` into the vendor-neutral
Qernel intermediate dict format consumed by :class:`~qos_engine.frontend.analyzer.Analyzer`.

The Qernel dict schema
----------------------
::

    {
        "num_qubits":   int,
        "num_clbits":   int,
        "gates": [
            {
                "gate_id":       int,          # monotonically increasing
                "gate_type":     str,          # one of GateType values below
                "target_qubits": list[int],    # logical qubit indices
                "control_qubits": list[int],   # logical qubit indices (empty for 1-q gates)
                "params":        list[float],  # rotation angles etc., empty if none
            },
            ...
        ],
        "dependencies": list[tuple[int, int]], # (predecessor_id, successor_id) gate-level edges
    }

Supported gate names (Qiskit name → QOS GateType string)
---------------------------------------------------------
    h, x, y, z, s, t, rx, ry, rz, cx, cy, cz, ccx, swap, measure, reset, barrier
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical gate-type strings shared across the whole QOS engine.
# ---------------------------------------------------------------------------
_QISKIT_TO_QOS: Dict[str, str] = {
    "h": "H",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "s": "S",
    "sdg": "S_DG",
    "t": "T",
    "tdg": "T_DG",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "cx": "CX",
    "cy": "CY",
    "cz": "CZ",
    "ccx": "CCX",
    "swap": "SWAP",
    "measure": "MEASURE",
    "reset": "RESET",
    "barrier": "BARRIER",
}

_UNKNOWN_GATE_TYPE = "UNKNOWN"


class QiskitAdapter:
    """Convert a Qiskit :class:`~qiskit.QuantumCircuit` to a Qernel dict.

    The conversion proceeds in three phases:

    1. **Gate enumeration** – iterate the circuit instructions and assign a
       stable ``gate_id`` to every instruction (including measurements,
       resets, and barriers).
    2. **Gate classification** – map each Qiskit gate name to the
       engine-internal ``gate_type`` string via :meth:`_map_gate_type`.
    3. **Dependency extraction** – convert the Qiskit
       :class:`~qiskit.dagcircuit.DAGCircuit` edge set into ``(pred_id,
       succ_id)`` pairs via :meth:`_build_dependencies`.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def convert(self, circuit: QuantumCircuit) -> Dict[str, Any]:
        """Convert *circuit* and return a Qernel-compatible dict.

        Parameters
        ----------
        circuit:
            The Qiskit circuit to convert.

        Returns
        -------
        dict
            Qernel intermediate representation dict (see module docstring).
        """
        dag: DAGCircuit = circuit_to_dag(circuit)

        # Build a mapping: DAGOpNode → gate_id so we can cross-reference
        # during dependency extraction.
        node_to_id: Dict[int, int] = {}  # DAG node_id → gate_id
        gates: List[Dict[str, Any]] = []
        gate_id = 0

        for node in dag.topological_op_nodes():
            qubit_indices: List[int] = [
                circuit.find_bit(q).index for q in node.qargs
            ]
            # Separate control qubits from target qubits for multi-qubit gates.
            control_qubits, target_qubits = self._split_control_target(
                node.op.name, qubit_indices
            )

            gate_entry: Dict[str, Any] = {
                "gate_id": gate_id,
                "gate_type": self._map_gate_type(node.op.name),
                "target_qubits": target_qubits,
                "control_qubits": control_qubits,
                "params": [float(p) for p in node.op.params],
            }
            gates.append(gate_entry)
            node_to_id[id(node)] = gate_id
            gate_id += 1

        dependencies = self._build_qubit_dependencies(gates)

        return {
            "num_qubits": circuit.num_qubits,
            "num_clbits": circuit.num_clbits,
            "gates": gates,
            "dependencies": dependencies,
            "gate_count": {
                str(name).lower(): int(count)
                for name, count in circuit.count_ops().items()
            },
        }

    # ------------------------------------------------------------------
    # Gate-type mapping
    # ------------------------------------------------------------------

    def _map_gate_type(self, qiskit_name: str) -> str:
        """Map a Qiskit gate name to the QOS canonical gate-type string.

        Parameters
        ----------
        qiskit_name:
            Lower-case Qiskit instruction name (e.g. ``"cx"``, ``"h"``).

        Returns
        -------
        str
            QOS gate type string.  Falls back to ``"UNKNOWN"`` for gates not
            in the supported set (with a debug-level log message).
        """
        result = _QISKIT_TO_QOS.get(qiskit_name.lower(), _UNKNOWN_GATE_TYPE)
        if result == _UNKNOWN_GATE_TYPE:
            logger.debug(
                "QiskitAdapter: unrecognised gate '%s' mapped to UNKNOWN.",
                qiskit_name,
            )
        return result

    # ------------------------------------------------------------------
    # Dependency extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_qubit_dependencies(
        gates: List[Dict[str, Any]],
    ) -> List[Tuple[int, int]]:
        """Build gate dependencies from the most recent gate on each qubit."""
        dependencies: List[Tuple[int, int]] = []
        seen: set[Tuple[int, int]] = set()
        last_gate_by_qubit: Dict[int, int] = {}

        for gate in gates:
            gate_id = int(gate["gate_id"])
            involved = sorted(set(gate.get("target_qubits", []) + gate.get("control_qubits", [])))
            for qubit in involved:
                predecessor = last_gate_by_qubit.get(qubit)
                if predecessor is not None:
                    edge = (predecessor, gate_id)
                    if edge not in seen:
                        dependencies.append(edge)
                        seen.add(edge)
                last_gate_by_qubit[qubit] = gate_id

        return dependencies

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_control_target(
        gate_name: str,
        qubit_indices: List[int],
    ) -> Tuple[List[int], List[int]]:
        """Split a flat qubit list into (control_qubits, target_qubits).

        The convention used throughout QOS:

        * Single-qubit gates → control_qubits = [], target_qubits = [q0]
        * CX, CY, CZ        → control_qubits = [q0], target_qubits = [q1]
        * CCX               → control_qubits = [q0, q1], target_qubits = [q2]
        * SWAP, measure, reset, barrier → control_qubits = [], target_qubits = all qubits

        Parameters
        ----------
        gate_name:
            Lower-case Qiskit gate name.
        qubit_indices:
            All qubit indices that the gate acts on, in Qiskit order.

        Returns
        -------
        (control_qubits, target_qubits)
        """
        name = gate_name.lower()
        if name in {"cx", "cy", "cz"}:
            return [qubit_indices[0]], [qubit_indices[1]]
        if name == "ccx":
            return [qubit_indices[0], qubit_indices[1]], [qubit_indices[2]]
        # Everything else: no explicit control register.
        return [], list(qubit_indices)
