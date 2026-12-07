"""Integration adapters for native compiler passes.

The Rust/PyO3 extension is optional at runtime.  When it is unavailable, the
Python optimizer remains authoritative and continues to operate normally.
"""

from __future__ import annotations

from typing import Any, Dict, List


class NativeRustOptimizationPass:
    """Apply original Rust/PyO3 rewrites to a vendor-neutral Qernel.

    The pass is optional.  If ``qos_compiler_core`` is unavailable, the input
    Qernel is returned unchanged.
    """

    name = "NativeRustOptimization"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        """Run native barrier, inverse-pair, and RZ optimization passes."""
        try:
            import qos_compiler_core
        except ImportError:
            return qernel

        gates: List[Dict[str, Any]] = qernel.get("gates", [])
        if not gates:
            return qernel

        circuit = qos_compiler_core.NativeCircuit(int(qernel.get("num_qubits", 1)))
        for gate in gates:
            name = str(gate.get("gate_type", "CUSTOM")).lower()
            qubits = gate.get("control_qubits", []) + gate.get("target_qubits", [])
            qubits = list(dict.fromkeys(int(qubit) for qubit in qubits))
            if not qubits:
                continue
            circuit.add_gate(name, qubits, gate.get("params", []))

        circuit.remove_barriers()
        circuit.cancel_adjacent_inverse_pairs()
        circuit.merge_rz()

        rebuilt: List[Dict[str, Any]] = []
        for gate_id, native_gate in enumerate(circuit.gates()):
            name = native_gate.name.upper()
            qubits = list(native_gate.qubits)
            if name in {"CX", "CY", "CZ"} and len(qubits) >= 2:
                controls = [qubits[0]]
                targets = qubits[1:]
            elif name == "CCX" and len(qubits) >= 3:
                controls = qubits[:2]
                targets = qubits[2:]
            else:
                controls = []
                targets = qubits

            rebuilt.append(
                {
                    "gate_id": gate_id,
                    "gate_type": name,
                    "target_qubits": targets,
                    "control_qubits": controls,
                    "params": list(native_gate.params),
                }
            )

        qernel["gates"] = rebuilt
        qernel["dependencies"] = self._build_dependencies(rebuilt)
        qernel["native_rust_passes"] = ["remove_barriers", "cancel_adjacent_inverse_pairs", "merge_rz"]
        return qernel

    @staticmethod
    def _build_dependencies(gates: List[Dict[str, Any]]) -> List[Any]:
        dependencies = []
        last_gate_by_qubit: Dict[int, int] = {}
        for gate in gates:
            gate_id = int(gate["gate_id"])
            involved = set(gate.get("target_qubits", []) + gate.get("control_qubits", []))
            for qubit in involved:
                predecessor = last_gate_by_qubit.get(qubit)
                if predecessor is not None:
                    dependencies.append((predecessor, gate_id))
                last_gate_by_qubit[qubit] = gate_id
        return dependencies
