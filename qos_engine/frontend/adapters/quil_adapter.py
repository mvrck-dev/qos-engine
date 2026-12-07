"""Native Rigetti Quil frontend adapter converting Quil text into canonical Qernel dicts."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Set, Tuple

_QUIL_TO_QOS: Dict[str, str] = {
    "I": "I",
    "H": "H",
    "X": "X",
    "Y": "Y",
    "Z": "Z",
    "S": "S",
    "T": "T",
    "RX": "RX",
    "RY": "RY",
    "RZ": "RZ",
    "CNOT": "CX",
    "CX": "CX",
    "CY": "CY",
    "CZ": "CZ",
    "SWAP": "SWAP",
    "CCNOT": "CCX",
    "RESET": "RESET",
    "MEASURE": "MEASURE",
}

_GATE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s*(.*)$")


def _eval_angle(expr: str) -> float:
    safe_ns = {"pi": math.pi, "__builtins__": {}}
    return float(eval(expr.strip(), safe_ns, {}))


class QuilAdapter:
    """Parse Rigetti Quil source text into the vendor-neutral Qernel IR schema."""

    def convert(self, quil_source: str) -> Dict[str, Any]:
        """Convert Quil text into a canonical Qernel dict (zero external SDK dependencies)."""
        if not isinstance(quil_source, str) or not quil_source.strip():
            raise ValueError("QuilAdapter: input Quil source must be a non-empty string")

        gates: List[Dict[str, Any]] = []
        dependencies: List[Tuple[int, int]] = []
        seen_deps: Set[Tuple[int, int]] = set()
        last_on_qubit: Dict[int, int] = {}
        max_qubit = -1
        num_clbits = 0

        for raw_line in quil_source.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith(("PRAGMA", "DECLARE", "DEFCIRCUIT", "DEFGATE", "LABEL", "JUMP", "WAIT", "NOP", "HALT")):
                continue

            match = _GATE_RE.match(line)
            if not match:
                raise ValueError(f"QuilAdapter: cannot parse Quil instruction '{line}'")

            op_raw, param_str, args_str = match.group(1).upper(), match.group(2), match.group(3)
            if op_raw not in _QUIL_TO_QOS:
                raise ValueError(f"QuilAdapter: unsupported Quil operation '{op_raw}'")

            gate_type = _QUIL_TO_QOS[op_raw]
            params: List[float] = []
            if param_str is not None and param_str.strip():
                params = [_eval_angle(p) for p in param_str.split(",") if p.strip()]

            tokens = [tok.strip() for tok in args_str.split() if tok.strip()]
            if op_raw == "MEASURE":
                if not tokens:
                    raise ValueError(f"QuilAdapter: MEASURE missing qubit index in '{line}'")
                qubits = [int(tokens[0])]
                num_clbits += 1
            elif op_raw == "RESET":
                qubits = [int(tokens[0])] if tokens else []
            else:
                if not tokens:
                    raise ValueError(f"QuilAdapter: gate '{op_raw}' requires qubit operands")
                qubits = [int(tok) for tok in tokens]

            for q in qubits:
                if q < 0:
                    raise ValueError(f"QuilAdapter: negative qubit index {q}")
                if q > max_qubit:
                    max_qubit = q

            if gate_type in {"CX", "CY", "CZ"} and len(qubits) >= 2:
                controls, targets = [qubits[0]], qubits[1:]
            elif gate_type == "CCX" and len(qubits) >= 3:
                controls, targets = qubits[:2], qubits[2:]
            else:
                controls, targets = [], qubits

            gate_id = len(gates)
            gates.append({
                "gate_id": gate_id,
                "gate_type": gate_type,
                "target_qubits": targets,
                "control_qubits": controls,
                "params": params,
            })

            for q in qubits:
                prev = last_on_qubit.get(q)
                if prev is not None and (prev, gate_id) not in seen_deps:
                    dependencies.append((prev, gate_id))
                    seen_deps.add((prev, gate_id))
                last_on_qubit[q] = gate_id

        if max_qubit < 0 and not gates:
            raise ValueError("QuilAdapter: Quil source contains no quantum instructions")

        return {
            "num_qubits": max(max_qubit + 1, 1),
            "num_clbits": num_clbits,
            "gates": gates,
            "dependencies": dependencies,
        }
