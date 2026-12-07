"""
QOS Optimizer: Middle-End passes that transform the Qernel to reduce noise.
Based on QOS paper Section 6.

All passes operate on the vendor-neutral Qernel data dict.
They do NOT touch any Qiskit or hardware-specific objects.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from .native_passes import NativeRustOptimizationPass

logger = logging.getLogger(__name__)


# ─── Base Pass ────────────────────────────────────────────────────────────────

class OptimizationPass(ABC):
    """
    Base class for all middle-end optimization passes.
    Every pass receives the full Qernel data dict and returns a modified copy.
    """

    @abstractmethod
    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


# ─── Gate Cancellation Pass ───────────────────────────────────────────────────

# Gates that are their own inverse (G·G = I)
_SELF_INVERSE: Set[str] = {"H", "X", "Y", "Z", "CX", "CY", "CZ", "SWAP"}

# Pairs (A, B) where A followed immediately by B on the same qubits = identity
_INVERSE_PAIRS: Dict[str, Set[str]] = {
    "S": {"SDG", "S_DG"},
    "SDG": {"S"},
    "S_DG": {"S"},
    "T": {"TDG", "T_DG"},
    "TDG": {"T"},
    "T_DG": {"T"},
}


class GateCancellationPass(OptimizationPass):
    """
    Dead-code elimination on the QIR.

    Finds adjacent gate pairs that cancel each other out (e.g., H·H = I,
    CNOT·CNOT = I) and removes them from the gate list, re-wiring dependencies.

    Analogous to classical dead-code elimination.
    """

    @property
    def name(self) -> str:
        return "GateCancellation"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        import copy
        qernel = copy.deepcopy(qernel)

        gates: List[Dict] = qernel.get("gates", [])
        deps: List[Tuple[int, int]] = qernel.get("dependencies", [])

        cancelled: Set[int] = set()
        changed = True

        while changed:
            changed = False
            # Build: gate_id -> list of successor gate_ids
            successors: Dict[int, List[int]] = {g["gate_id"]: [] for g in gates}
            predecessors: Dict[int, List[int]] = {g["gate_id"]: [] for g in gates}
            for (a, b) in deps:
                successors[a].append(b)
                predecessors[b].append(a)

            gate_map: Dict[int, Dict] = {g["gate_id"]: g for g in gates}

            for g in gates:
                gid = g["gate_id"]
                if gid in cancelled:
                    continue

                gtype = g["gate_type"]
                qubits = tuple(sorted(g.get("target_qubits", []) + g.get("control_qubits", [])))

                # Check all successors for cancellation opportunity
                for succ_id in successors.get(gid, []):
                    if succ_id in cancelled:
                        continue
                    succ = gate_map[succ_id]
                    succ_qubits = tuple(sorted(succ.get("target_qubits", []) + succ.get("control_qubits", [])))

                    if qubits != succ_qubits:
                        continue

                    can_cancel = (
                        (gtype in _SELF_INVERSE and succ["gate_type"] == gtype)
                        or (succ["gate_type"] in _INVERSE_PAIRS.get(gtype, set()))
                    )

                    # Only cancel if the two gates have no other predecessors/successors
                    # in between (i.e., they are adjacent on these qubits)
                    succ_preds = [p for p in predecessors.get(succ_id, []) if p not in cancelled]
                    if can_cancel and succ_preds == [gid]:
                        cancelled.add(gid)
                        cancelled.add(succ_id)
                        # Re-wire: predecessors of gid → successors of succ_id
                        for pred_id in predecessors.get(gid, []):
                            for next_id in successors.get(succ_id, []):
                                if (pred_id, next_id) not in deps:
                                    deps.append((pred_id, next_id))
                        changed = True
                        break

        qernel["gates"] = [g for g in gates if g["gate_id"] not in cancelled]
        qernel["dependencies"] = [
            (a, b) for (a, b) in deps
            if a not in cancelled and b not in cancelled
        ]
        cancelled_count = len(cancelled)
        if cancelled_count:
            logger.info("GateCancellation: removed %d gates", cancelled_count)
        return qernel


# ─── Frozen Qubits Pass ───────────────────────────────────────────────────────

class FrozenQubitsPass(OptimizationPass):
    """
    Hotspot qubit removal.

    Identifies qubits with degree (number of 2-qubit gates) above the threshold
    in the Refined QIR and removes all gates acting on them, replacing them with
    RESET operations. This trades accuracy on those qubits for reduced circuit
    noise on the remaining qubits.

    Reference: QOS paper Section 6, FrozenQubits [4].
    """

    def __init__(self, degree_threshold: int = 4, budget: int = 1):
        """
        Args:
            degree_threshold: qubits with degree > this are hotspot candidates.
            budget: max number of qubits to freeze (user's optimization_budget).
        """
        self._threshold = degree_threshold
        self._budget = budget

    @property
    def name(self) -> str:
        return "FrozenQubits"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        import copy
        qernel = copy.deepcopy(qernel)

        refined_edges_raw = qernel.get("refined_qir_edges", {})
        refined_edges: Dict[Tuple[int, int], int] = {}
        if isinstance(refined_edges_raw, dict):
            for key, weight in refined_edges_raw.items():
                try:
                    q1, q2 = (int(v) for v in str(key).split(",", 1))
                    refined_edges[(q1, q2)] = int(weight)
                except (TypeError, ValueError):
                    continue
        elif isinstance(refined_edges_raw, list):
            for edge in refined_edges_raw:
                if isinstance(edge, dict):
                    qubits = edge.get("qubits", [])
                    if len(qubits) == 2:
                        refined_edges[(int(qubits[0]), int(qubits[1]))] = int(edge.get("weight", 0))

        if not refined_edges:
            return qernel

        # Compute degree per qubit in the Refined QIR
        qubit_degree: Dict[int, int] = {}
        for (q1, q2), w in refined_edges.items():
            qubit_degree[q1] = qubit_degree.get(q1, 0) + w
            qubit_degree[q2] = qubit_degree.get(q2, 0) + w

        # Select hotspot qubits above threshold, sorted by degree desc, capped by budget
        hotspots: List[int] = sorted(
            [q for q, d in qubit_degree.items() if d > self._threshold],
            key=lambda q: qubit_degree[q],
            reverse=True,
        )[: self._budget]

        if not hotspots:
            return qernel

        frozen_set = set(hotspots)
        logger.info("FrozenQubits: freezing qubits %s", frozen_set)

        # Remove all gates involving frozen qubits
        gates: List[Dict] = qernel.get("gates", [])
        removed_ids: Set[int] = set()
        for g in gates:
            involved = set(g.get("target_qubits", [])) | set(g.get("control_qubits", []))
            if involved & frozen_set:
                removed_ids.add(g["gate_id"])

        qernel["gates"] = [g for g in gates if g["gate_id"] not in removed_ids]
        qernel["dependencies"] = [
            (a, b) for (a, b) in qernel.get("dependencies", [])
            if a not in removed_ids and b not in removed_ids
        ]
        qernel["frozen_qubits"] = list(frozen_set)

        return qernel


# ─── Circuit Cutter Pass ──────────────────────────────────────────────────────

class CircuitCutterPass(OptimizationPass):
    """
    Circuit cutting / knitting.

    Identifies edges in the Refined QIR with weight = 1 (a single 2-qubit gate
    connects two otherwise-independent qubit groups) and replaces that gate with
    a virtual gate. The circuit is then split into two sub-Qernels that can be
    executed independently on smaller (lower-noise) hardware partitions.

    The Knitter post-processes results to reconstruct the full probability
    distribution via tensor product / classical post-processing.

    Reference: QOS paper Section 6, CutQC [85].
    """

    def __init__(self, budget: int = 2):
        """
        Args:
            budget: max number of cuts to apply (user's optimization_budget b).
        """
        self._budget = budget

    @property
    def name(self) -> str:
        return "CircuitCutter"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        import copy
        qernel = copy.deepcopy(qernel)

        refined_edges_raw = qernel.get("refined_qir_edges", {})
        cut_candidates: List[Dict[str, Any]] = []
        if isinstance(refined_edges_raw, dict):
            for key, weight in refined_edges_raw.items():
                try:
                    q1, q2 = (int(v) for v in str(key).split(",", 1))
                    if int(weight) == 1:
                        cut_candidates.append({"qubits": [q1, q2], "weight": 1})
                except (TypeError, ValueError):
                    continue
        elif isinstance(refined_edges_raw, list):
            cut_candidates = [e for e in refined_edges_raw if e.get("weight", 0) == 1]

        if not cut_candidates:
            return qernel

        cuts_applied = 0
        cut_gate_ids: List[int] = []

        for candidate in cut_candidates:
            if cuts_applied >= self._budget:
                break
            q1, q2 = candidate["qubits"]

            # Find the single 2-qubit gate between q1 and q2
            for gate in qernel.get("gates", []):
                involved = set(gate.get("target_qubits", [])) | set(gate.get("control_qubits", []))
                if involved == {q1, q2}:
                    gate["is_virtual_cut"] = True
                    gate["gate_type"] = gate.get("gate_type", "UNKNOWN")
                    cut_gate_ids.append(gate["gate_id"])
                    cuts_applied += 1
                    break

        qernel["cut_gate_ids"] = cut_gate_ids
        qernel["num_cuts"] = cuts_applied
        if cuts_applied:
            logger.info("CircuitCutter: applied %d cut(s) at gates %s", cuts_applied, cut_gate_ids)
        return qernel


# ─── Optimizer Pipeline ───────────────────────────────────────────────────────

class Optimizer:
    """
    Composes and runs the middle-end optimization pass pipeline.

    Passes are applied in order. Each pass receives the full Qernel data dict
    and returns a (potentially modified) copy.
    """

    def __init__(self, optimization_budget: int = 2):
        self._budget = optimization_budget
        self._passes: List[Union[OptimizationPass, NativeRustOptimizationPass]] = [
            GateCancellationPass(),
            NativeRustOptimizationPass(),
            FrozenQubitsPass(degree_threshold=4, budget=max(1, optimization_budget // 2)),
            CircuitCutterPass(budget=optimization_budget),
        ]

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        """Apply all passes in order and return the optimized Qernel data dict."""
        for p in self._passes:
            try:
                qernel = p.run(qernel)
                logger.debug("Pass %s complete", p.name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pass %s raised %s — skipping", p.name, exc)

        gate_count: Dict[str, int] = {}
        for gate in qernel.get("gates", []):
            gate_type = str(gate.get("gate_type", "UNKNOWN")).lower()
            gate_count[gate_type] = gate_count.get(gate_type, 0) + 1
        qernel["gate_count"] = gate_count
        return qernel

    def add_pass(self, p: Union[OptimizationPass, NativeRustOptimizationPass], index: Optional[int] = None) -> None:
        if index is None:
            self._passes.append(p)
        else:
            self._passes.insert(index, p)


# Public, descriptive alias used by orchestration code and external callers.
OptimizerPipeline = Optimizer
