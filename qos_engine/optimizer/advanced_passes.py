"""Advanced middle-end compiler passes: SU(2) 1Q fusion, commutative CX cancellation, dead-qubit compaction."""

from __future__ import annotations

import cmath
import copy
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .passes import OptimizationPass

_SINGLE_Q_GATES = {"H", "X", "Y", "Z", "S", "SDG", "S_DG", "T", "TDG", "T_DG", "RX", "RY", "RZ"}
_CX_CONTROL_COMMUTING = {"Z", "S", "SDG", "S_DG", "T", "TDG", "T_DG", "RZ"}
_CX_TARGET_COMMUTING = {"X"}


def _single_qubit_matrix(gate_type: str, params: List[float]) -> Optional[np.ndarray]:
    """Return the exact 2x2 unitary matrix for canonical single-qubit gates."""
    g = gate_type.upper()
    theta = float(params[0]) if params else 0.0
    if g == "H":
        return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    if g == "X":
        return np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    if g == "Y":
        return np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    if g == "Z":
        return np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    if g == "S":
        return np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
    if g in {"SDG", "S_DG"}:
        return np.array([[1.0, 0.0], [0.0, -1j]], dtype=complex)
    if g == "T":
        return np.array([[1.0, 0.0], [0.0, cmath.exp(1j * math.pi / 4.0)]], dtype=complex)
    if g in {"TDG", "T_DG"}:
        return np.array([[1.0, 0.0], [0.0, cmath.exp(-1j * math.pi / 4.0)]], dtype=complex)
    if g == "RX":
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if g == "RY":
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if g == "RZ":
        return np.array([[cmath.exp(-0.5j * theta), 0.0], [0.0, cmath.exp(0.5j * theta)]], dtype=complex)
    return None


def _zyz_decompose(u: np.ndarray) -> List[Tuple[str, float]]:
    """Decompose a U(2) matrix into a minimal sequence of (gate_name, angle) in circuit order."""
    det = np.linalg.det(u)
    if abs(det) < 1e-12:
        return []
    v = u / cmath.sqrt(det)

    sin_half = min(1.0, abs(v[1, 0]))
    cos_half = min(1.0, abs(v[0, 0]))
    theta = 2.0 * math.atan2(sin_half, cos_half)

    if sin_half < 1e-10:
        # Pure Z rotation up to global phase
        angle = cmath.phase(v[1, 1] / v[0, 0]) if abs(v[0, 0]) > 1e-12 else 0.0
        angle = _wrap_angle(angle)
        return [("RZ", angle)] if abs(angle) > 1e-10 else []

    if cos_half < 1e-10:
        # Pure X/Y flip up to Z phase: Rz(phi) @ Ry(pi)
        phi = _wrap_angle(cmath.phase(v[1, 0]) - cmath.phase(-v[0, 1]))
        ops: List[Tuple[str, float]] = [("RY", math.pi)]
        if abs(phi) > 1e-10:
            ops.append(("RZ", phi))
        return ops

    alpha_plus = cmath.phase(v[1, 1])
    alpha_minus = cmath.phase(v[1, 0])
    phi = _wrap_angle(alpha_plus + alpha_minus)
    lam = _wrap_angle(alpha_plus - alpha_minus)

    seq: List[Tuple[str, float]] = []
    if abs(lam) > 1e-10:
        seq.append(("RZ", lam))
    if abs(theta) > 1e-10:
        seq.append(("RY", theta))
    if abs(phi) > 1e-10:
        seq.append(("RZ", phi))
    return seq


def _wrap_angle(angle: float) -> float:
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if abs(wrapped + math.pi) < 1e-12:
        return math.pi
    return wrapped


def _rebuild_dependencies(gates: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    deps: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    last: Dict[int, int] = {}
    for idx, gate in enumerate(gates):
        gate["gate_id"] = idx
        qs = sorted(set(gate.get("control_qubits", []) + gate.get("target_qubits", [])))
        for q in qs:
            prev = last.get(q)
            if prev is not None and (prev, idx) not in seen:
                deps.append((prev, idx))
                seen.add((prev, idx))
            last[q] = idx
    return deps


class OneQubitFusionPass(OptimizationPass):
    """Fuse runs of consecutive single-qubit gates on each wire via SU(2) ZYZ synthesis."""

    @property
    def name(self) -> str:
        return "OneQubitFusion"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        qernel = copy.deepcopy(qernel)
        gates: List[Dict[str, Any]] = qernel.get("gates", [])
        if not gates:
            return qernel

        new_gates: List[Dict[str, Any]] = []
        pending_u: Dict[int, np.ndarray] = {}

        def _flush(qubit: int) -> None:
            mat = pending_u.pop(qubit, None)
            if mat is None:
                return
            for gname, angle in _zyz_decompose(mat):
                new_gates.append({
                    "gate_id": len(new_gates),
                    "gate_type": gname,
                    "target_qubits": [qubit],
                    "control_qubits": [],
                    "params": [float(angle)],
                })

        for g in gates:
            gtype = str(g.get("gate_type", "UNKNOWN")).upper()
            ctrls = list(g.get("control_qubits", []))
            tgts = list(g.get("target_qubits", []))
            if not ctrls and len(tgts) == 1 and gtype in _SINGLE_Q_GATES:
                q = int(tgts[0])
                mat = _single_qubit_matrix(gtype, [float(p) for p in g.get("params", [])])
                if mat is not None:
                    pending_u[q] = mat if q not in pending_u else (mat @ pending_u[q])
                    continue

            for q in sorted(set(ctrls + tgts)):
                _flush(q)
            new_gates.append(copy.deepcopy(g))

        for q in sorted(list(pending_u.keys())):
            _flush(q)

        qernel["gates"] = new_gates
        qernel["dependencies"] = _rebuild_dependencies(new_gates)
        return qernel


class CommutativeCXCancellationPass(OptimizationPass):
    """Cancel CX pairs across intervening commuting single-qubit gates (Z/RZ on control, X on target)."""

    @property
    def name(self) -> str:
        return "CommutativeCXCancellation"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        qernel = copy.deepcopy(qernel)
        gates: List[Dict[str, Any]] = copy.deepcopy(qernel.get("gates", []))
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(gates):
                g = gates[i]
                if str(g.get("gate_type", "")).upper() != "CX":
                    i += 1
                    continue
                c_q = g.get("control_qubits", [None])[0]
                t_q = g.get("target_qubits", [None])[0]
                if c_q is None or t_q is None:
                    i += 1
                    continue

                match_j: Optional[int] = None
                for j in range(i + 1, len(gates)):
                    cand = gates[j]
                    ctype = str(cand.get("gate_type", "")).upper()
                    cc = cand.get("control_qubits", [])
                    ct = cand.get("target_qubits", [])
                    involved = set(cc + ct)
                    if ctype == "CX" and cc == [c_q] and ct == [t_q]:
                        match_j = j
                        break
                    if c_q not in involved and t_q not in involved:
                        continue
                    if not cc and len(ct) == 1:
                        q_wire = ct[0]
                        if q_wire == c_q and ctype in _CX_CONTROL_COMMUTING:
                            continue
                        if q_wire == t_q and ctype in _CX_TARGET_COMMUTING:
                            continue
                    break

                if match_j is not None:
                    del gates[match_j]
                    del gates[i]
                    changed = True
                    break
                i += 1

        qernel["gates"] = gates
        qernel["dependencies"] = _rebuild_dependencies(gates)
        return qernel


class DeadQubitEliminationPass(OptimizationPass):
    """Remove unused logical qubits and compact active qubit indices to 0..k-1."""

    @property
    def name(self) -> str:
        return "DeadQubitElimination"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        qernel = copy.deepcopy(qernel)
        gates: List[Dict[str, Any]] = qernel.get("gates", [])
        active: Set[int] = set()
        for g in gates:
            active.update(int(q) for q in g.get("control_qubits", []) + g.get("target_qubits", []))

        ordered = sorted(active)
        if not ordered:
            qernel["qubit_compaction_map"] = {}
            qernel["num_qubits"] = 0
            return qernel

        remap = {orig: new for new, orig in enumerate(ordered)}
        for g in gates:
            g["control_qubits"] = [remap[int(q)] for q in g.get("control_qubits", [])]
            g["target_qubits"] = [remap[int(q)] for q in g.get("target_qubits", [])]

        qernel["num_qubits"] = len(ordered)
        qernel["qubit_compaction_map"] = remap
        qernel["dependencies"] = _rebuild_dependencies(gates)
        return qernel
