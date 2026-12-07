"""Adapter between Python Qernel dictionaries and the C++ PyBind11 QIR core."""

from __future__ import annotations

from typing import Any, Dict

_GATE_TYPES = {
    "H": "H", "X": "X", "Y": "Y", "Z": "Z", "S": "S", "T": "T",
    "RX": "RX", "RY": "RY", "RZ": "RZ", "CX": "CX", "CY": "CY",
    "CZ": "CZ", "SWAP": "SWAP", "ISWAP": "ISWAP", "CCX": "CCX",
    "MEASURE": "MEASURE", "RESET": "RESET", "BARRIER": "BARRIER",
}


def to_native_qernel(qernel: Dict[str, Any]):
    """Convert a vendor-neutral Qernel dictionary to `qos_ir_core.Qernel`.

    This function is an integration boundary; Python behavior remains available
    when the native extension has not been built.
    """
    try:
        import qos_ir_core
    except ImportError:
        return None

    native = qos_ir_core.Qernel()
    gate_name_to_enum = _native_gate_enum(qos_ir_core)

    for gate in qernel.get("gates", []):
        gate_id = int(gate["gate_id"])
        gate_type_name = str(gate.get("gate_type", "CUSTOM")).upper()
        enum_type = gate_name_to_enum.get(gate_type_name, qos_ir_core.GateType.CUSTOM)
        targets = [int(q) for q in gate.get("target_qubits", [])]
        controls = [int(q) for q in gate.get("control_qubits", [])]
        if not targets:
            if controls:
                targets = controls
                controls = []
            else:
                continue
        native.qir.add_gate_node(gate_id, enum_type, targets, controls)

    for predecessor, successor in qernel.get("dependencies", []):
        if native.qir.has_node(int(predecessor)) and native.qir.has_node(int(successor)):
            native.qir.add_dependency_edge(int(predecessor), int(successor))

    native.compute_static_properties()
    return native


def _native_gate_enum(qos_ir_core):
    return {
        name: getattr(qos_ir_core.GateType, name)
        for name in _GATE_TYPES
        if hasattr(qos_ir_core.GateType, name)
    }
