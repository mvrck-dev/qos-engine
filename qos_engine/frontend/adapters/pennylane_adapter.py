"""
qos_engine/frontend/adapters/pennylane_adapter.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Converts PennyLane :class:`~pennylane.tape.QuantumTape` objects into the
vendor-neutral Qernel dict format.

PennyLane is an **optional** dependency.  This module imports it lazily
inside ``__init__`` and guards every public method with an availability check
so that the rest of the QOS engine can be imported even if PennyLane is not
installed.

Supported PennyLane operations
-------------------------------
==================  ==========
PennyLane class     QOS type
==================  ==========
Hadamard            H
PauliX              X
PauliY              Y
PauliZ              Z
S                   S
T                   T
RX                  RX
RY                  RY
RZ                  RZ
CNOT                CX
CY                  CY
CZ                  CZ
Toffoli             CCX
SWAP                SWAP
Measure             MEASURE
BasisState (reset)  RESET
Barrier             BARRIER
==================  ==========

Any unrecognised operation is mapped to ``"UNKNOWN"`` with a debug log.

Dependency model
----------------
PennyLane tapes do not carry an explicit DAG; we build gate-order dependencies
by tracking, for every qubit wire, the id of the **last gate that touched it**.
When a new gate arrives on a wire, an edge is added from that last gate to the
new one.  This yields the minimal sequential ordering per wire, which mirrors
the Qiskit DAG topology for non-commuting gate sequences.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PennyLane → QOS gate-type map.
# ---------------------------------------------------------------------------
_PL_TO_QOS: Dict[str, str] = {
    "Hadamard": "H",
    "PauliX": "X",
    "PauliY": "Y",
    "PauliZ": "Z",
    "S": "S",
    "T": "T",
    "RX": "RX",
    "RY": "RY",
    "RZ": "RZ",
    "CNOT": "CX",
    "CY": "CY",
    "CZ": "CZ",
    "Toffoli": "CCX",
    "SWAP": "SWAP",
    "Measure": "MEASURE",
    "BasisState": "RESET",
    "Barrier": "BARRIER",
}

_UNKNOWN_GATE_TYPE = "UNKNOWN"

# Gates whose first wire is the *control* qubit and the last is the *target*.
_SINGLE_CONTROL_OPS: Set[str] = {"CNOT", "CY", "CZ"}
_DOUBLE_CONTROL_OPS: Set[str] = {"Toffoli"}


class PennyLaneAdapter:
    """Convert a PennyLane :class:`~pennylane.tape.QuantumTape` to a Qernel dict.

    Parameters
    ----------
    None – PennyLane availability is detected automatically at construction
    time.  Call :meth:`is_available` before using this adapter.

    Examples
    --------
    ::

        import pennylane as qml
        from qos_engine.frontend.adapters.pennylane_adapter import PennyLaneAdapter

        with qml.tape.QuantumTape() as tape:
            qml.Hadamard(wires=0)
            qml.CNOT(wires=[0, 1])
            qml.RZ(0.5, wires=1)

        adapter = PennyLaneAdapter()
        if adapter.is_available():
            qernel_data = adapter.convert_tape(tape)
    """

    def __init__(self) -> None:
        self._qml: Optional[Any] = None
        self._available: bool = False
        try:
            import pennylane as qml  # type: ignore[import]

            self._qml = qml
            self._available = True
            logger.debug("PennyLaneAdapter: PennyLane %s detected.", qml.version())
        except ImportError:
            logger.info(
                "PennyLaneAdapter: PennyLane not installed.  "
                "Install it with: pip install pennylane"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return ``True`` if PennyLane is importable in the current environment.

        Returns
        -------
        bool
        """
        return self._available

    def convert_tape(self, tape: Any) -> Dict[str, Any]:
        """Convert a PennyLane :class:`~pennylane.tape.QuantumTape` to a Qernel dict.

        Parameters
        ----------
        tape:
            A ``pennylane.tape.QuantumTape`` instance.  The type is
            declared as ``Any`` so that this module is importable even when
            PennyLane is absent.

        Returns
        -------
        dict
            Qernel intermediate representation dict compatible with
            :class:`~qos_engine.frontend.analyzer.Analyzer`.

        Raises
        ------
        RuntimeError
            If PennyLane is not installed.
        TypeError
            If *tape* is not a ``QuantumTape``.
        """
        self._assert_available()
        self._assert_tape(tape)

        # Collect the complete set of wire labels and build a stable
        # wire → logical-qubit-index mapping.
        all_wires: List[Any] = list(tape.wires)
        wire_to_idx: Dict[Any, int] = {w: i for i, w in enumerate(all_wires)}
        num_qubits: int = len(all_wires)

        # Count classical bits from measurement operations.
        num_clbits: int = sum(
            1
            for op in tape.operations + list(tape.measurements)
            if op.__class__.__name__ in {"MeasurementProcess", "Measure"}
        )

        gates: List[Dict[str, Any]] = []
        # last_gate_on_wire[wire_idx] = gate_id of the most recent gate
        # that touched this wire.
        last_gate_on_wire: Dict[int, int] = {}
        dependencies: List[Tuple[int, int]] = []
        seen_deps: Set[Tuple[int, int]] = set()
        gate_id: int = 0

        all_ops = list(tape.operations) + list(tape.measurements)
        for op in all_ops:
            op_name: str = op.__class__.__name__
            op_wires: List[int] = [wire_to_idx[w] for w in op.wires]

            control_qubits, target_qubits = self._split_control_target(
                op_name, op_wires
            )

            # Extract numerical parameters (angles etc.).
            try:
                params: List[float] = [float(p) for p in op.parameters]
            except (AttributeError, TypeError):
                params = []

            gate_entry: Dict[str, Any] = {
                "gate_id": gate_id,
                "gate_type": self._map_gate_type(op_name),
                "target_qubits": target_qubits,
                "control_qubits": control_qubits,
                "params": params,
            }
            gates.append(gate_entry)

            # Build dependencies: every qubit wire that feeds into this gate
            # creates an edge from the last gate on that wire.
            for wire_idx in op_wires:
                if wire_idx in last_gate_on_wire:
                    pred_id = last_gate_on_wire[wire_idx]
                    edge = (pred_id, gate_id)
                    if edge not in seen_deps:
                        dependencies.append(edge)
                        seen_deps.add(edge)
                last_gate_on_wire[wire_idx] = gate_id

            gate_id += 1

        return {
            "num_qubits": num_qubits,
            "num_clbits": num_clbits,
            "gates": gates,
            "dependencies": dependencies,
        }

    # ------------------------------------------------------------------
    # Gate-type mapping
    # ------------------------------------------------------------------

    def _map_gate_type(self, pl_class_name: str) -> str:
        """Map a PennyLane operation class name to the QOS gate-type string.

        Parameters
        ----------
        pl_class_name:
            ``op.__class__.__name__`` for a PennyLane operation.

        Returns
        -------
        str
            QOS gate type string.  Falls back to ``"UNKNOWN"`` for
            unrecognised operations.
        """
        result = _PL_TO_QOS.get(pl_class_name, _UNKNOWN_GATE_TYPE)
        if result == _UNKNOWN_GATE_TYPE:
            logger.debug(
                "PennyLaneAdapter: unrecognised op '%s' mapped to UNKNOWN.",
                pl_class_name,
            )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _split_control_target(
        op_name: str,
        wire_indices: List[int],
    ) -> Tuple[List[int], List[int]]:
        """Split wire indices into (control_qubits, target_qubits).

        Follows the same convention as
        :meth:`~qos_engine.frontend.adapters.qiskit_adapter.QiskitAdapter._split_control_target`.

        Parameters
        ----------
        op_name:
            PennyLane operation class name.
        wire_indices:
            Logical qubit indices in PennyLane wire order.

        Returns
        -------
        (control_qubits, target_qubits)
        """
        if op_name in _SINGLE_CONTROL_OPS:
            return [wire_indices[0]], [wire_indices[1]]
        if op_name in _DOUBLE_CONTROL_OPS:
            return [wire_indices[0], wire_indices[1]], [wire_indices[2]]
        return [], list(wire_indices)

    def _assert_available(self) -> None:
        """Raise :exc:`RuntimeError` if PennyLane is not installed."""
        if not self._available:
            raise RuntimeError(
                "PennyLaneAdapter: PennyLane is not installed.  "
                "Install it with: pip install pennylane"
            )

    def _assert_tape(self, tape: Any) -> None:
        """Raise :exc:`TypeError` if *tape* is not a QuantumTape."""
        if self._qml is None:
            return  # Already guarded by _assert_available.
        expected_type = self._qml.tape.QuantumTape
        if not isinstance(tape, expected_type):
            raise TypeError(
                f"PennyLaneAdapter.convert_tape expects a QuantumTape, "
                f"got {type(tape).__name__!r}."
            )
