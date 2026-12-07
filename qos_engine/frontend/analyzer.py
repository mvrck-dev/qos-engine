"""
qos_engine/frontend/analyzer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The QOS Frontend Analyzer.

Takes the raw dict produced by any adapter (Qiskit, OpenQASM, PennyLane) and
runs a pipeline of :class:`AnalysisPass` objects over it, enriching the dict
with computed properties used downstream by the Optimizer and Runtime layers.

Analysis passes
---------------
The default pipeline (in order):

1. :class:`HotspotGatePass`       – marks gates whose in-degree + out-degree
   exceeds a configurable threshold.
2. :class:`EntanglementRatioPass` – fraction of 2-qubit gates to all gates.
3. :class:`CriticalPathPass`      – longest dependency chain (critical depth).
4. :class:`RefinedQIRPass`        – weighted qubit-interaction graph
   (edge weight = number of 2-qubit gates between that qubit pair).

All passes are **non-destructive**: they only *add* new keys to the Qernel
dict and never mutate existing ones.

Qernel dict additions after analysis
-------------------------------------
::

    {
        # --- HotspotGatePass ---
        "hotspot_gate_ids":    list[int],      # gate_ids with degree > threshold
        "gate_degrees":        dict[int, int], # gate_id → in+out degree

        # --- EntanglementRatioPass ---
        "entanglement_ratio":  float,          # ∈ [0.0, 1.0]
        "num_two_qubit_gates": int,

        # --- CriticalPathPass ---
        "critical_path_length": int,           # number of gates on longest path

        # --- RefinedQIRPass ---
        "refined_qir_edges":   dict[str, int], # "qi,qj" → weight (qi < qj)
    }
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gate arity helpers
# ---------------------------------------------------------------------------

# Gate types that involve exactly two distinct qubits (control + target).
_TWO_QUBIT_TYPES = frozenset({"CX", "CY", "CZ", "SWAP"})
# Gate types that involve exactly three distinct qubits.
_THREE_QUBIT_TYPES = frozenset({"CCX"})


def _gate_qubit_count(gate: Dict[str, Any]) -> int:
    """Return the number of distinct qubits a gate acts on."""
    return len(gate["target_qubits"]) + len(gate["control_qubits"])


# ===========================================================================
# Base class
# ===========================================================================


class AnalysisPass:
    """Abstract base class for all frontend analysis passes.

    Subclasses must implement :meth:`run`.  A pass receives the Qernel dict,
    adds its own keys, and returns the (mutated) dict.  Passes must **not**
    remove or overwrite keys set by previous passes.
    """

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the pass over *qernel_data* and return the enriched dict.

        Parameters
        ----------
        qernel_data:
            The accumulated Qernel dict, already populated by all preceding
            passes in the pipeline.

        Returns
        -------
        dict
            The same dict object, extended with this pass's output keys.

        Raises
        ------
        NotImplementedError
            If a subclass does not override this method.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement run()."
        )


# ===========================================================================
# Pass 1: HotspotGatePass
# ===========================================================================


class HotspotGatePass(AnalysisPass):
    """Identify *hotspot gates* – nodes with degree above a threshold.

    The degree of a gate is defined as::

        degree(v) = in_degree(v) + out_degree(v)

    A gate is a hotspot if ``degree(v) > degree_threshold``.

    According to the QOS paper (§5.1), hotspot gates are the primary targets
    for the Frozen Qubits optimization pass because removing them reduces the
    critical entanglement paths in the circuit.

    Parameters
    ----------
    degree_threshold:
        Gates whose degree **strictly exceeds** this value are flagged.
        Defaults to ``3``.

    Added keys
    ----------
    ``"gate_degrees"``:
        ``dict[int, int]`` mapping every ``gate_id`` to its degree.
    ``"hotspot_gate_ids"``:
        ``list[int]`` of ``gate_id`` values for gates with degree above the
        threshold, sorted ascending.
    """

    def __init__(self, degree_threshold: int = 3) -> None:
        self._threshold = degree_threshold

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        gates: List[Dict[str, Any]] = qernel_data.get("gates", [])
        dependencies: List[Tuple[int, int]] = qernel_data.get("dependencies", [])

        # Initialise degree counters for every gate.
        degrees: Dict[int, int] = {g["gate_id"]: 0 for g in gates}

        for pred_id, succ_id in dependencies:
            degrees[pred_id] = degrees.get(pred_id, 0) + 1  # out-degree
            degrees[succ_id] = degrees.get(succ_id, 0) + 1  # in-degree

        hotspots = sorted(
            gid for gid, deg in degrees.items() if deg > self._threshold
        )

        qernel_data["gate_degrees"] = degrees
        qernel_data["hotspot_gate_ids"] = hotspots

        logger.debug(
            "HotspotGatePass: %d hotspot gate(s) found (threshold=%d).",
            len(hotspots),
            self._threshold,
        )
        return qernel_data


# ===========================================================================
# Pass 2: EntanglementRatioPass
# ===========================================================================


class EntanglementRatioPass(AnalysisPass):
    """Compute the ratio of 2-qubit gates to the total gate count.

    The entanglement ratio is defined as::

        ER = |{g ∈ gates : qubits(g) == 2}| / |gates|

    Barrier and measurement operations are excluded from both numerator and
    denominator because they are non-unitary / bookkeeping instructions.

    Added keys
    ----------
    ``"num_two_qubit_gates"``:
        ``int`` – count of strictly 2-qubit unitary gates.
    ``"entanglement_ratio"``:
        ``float`` ∈ [0.0, 1.0].  ``0.0`` when the circuit has no unitary
        gates.
    """

    _EXCLUDED_TYPES = frozenset({"MEASURE", "RESET", "BARRIER", "UNKNOWN"})

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        gates: List[Dict[str, Any]] = qernel_data.get("gates", [])

        unitary_gates = [
            g for g in gates if g.get("gate_type") not in self._EXCLUDED_TYPES
        ]
        two_qubit_gates = [g for g in unitary_gates if _gate_qubit_count(g) == 2]

        num_unitary = len(unitary_gates)
        num_two_q = len(two_qubit_gates)
        ratio = num_two_q / num_unitary if num_unitary > 0 else 0.0

        qernel_data["num_two_qubit_gates"] = num_two_q
        qernel_data["entanglement_ratio"] = round(ratio, 6)

        logger.debug(
            "EntanglementRatioPass: ER=%.4f  (%d / %d unitary gates).",
            ratio,
            num_two_q,
            num_unitary,
        )
        return qernel_data


# ===========================================================================
# Pass 3: CriticalPathPass
# ===========================================================================


class CriticalPathPass(AnalysisPass):
    """Compute the critical path length through the gate dependency DAG.

    The critical path length equals the number of gates on the longest
    directed path from any source node (in-degree 0) to any sink node
    (out-degree 0).  This is the circuit's *logical depth* when accounting
    for data dependencies.

    The algorithm is Kahn's topological-sort-based longest-path DP, which
    runs in **O(V + E)** time.

    Added keys
    ----------
    ``"critical_path_length"``:
        ``int`` – number of gates on the longest dependency chain.
        ``0`` when the circuit has no gates.
    """

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        gates: List[Dict[str, Any]] = qernel_data.get("gates", [])
        dependencies: List[Tuple[int, int]] = qernel_data.get("dependencies", [])

        if not gates:
            qernel_data["critical_path_length"] = 0
            return qernel_data

        # Build adjacency structures.
        in_degree: Dict[int, int] = {g["gate_id"]: 0 for g in gates}
        successors: Dict[int, List[int]] = defaultdict(list)

        for pred_id, succ_id in dependencies:
            successors[pred_id].append(succ_id)
            in_degree[succ_id] = in_degree.get(succ_id, 0) + 1

        # dp[gate_id] = length of the longest path ending at this gate
        dp: Dict[int, int] = {g["gate_id"]: 1 for g in gates}

        # Kahn's BFS topological sort.
        queue: deque[int] = deque(
            gid for gid, deg in in_degree.items() if deg == 0
        )
        while queue:
            node = queue.popleft()
            for succ in successors[node]:
                dp[succ] = max(dp[succ], dp[node] + 1)
                in_degree[succ] -= 1
                if in_degree[succ] == 0:
                    queue.append(succ)

        critical_path_length = max(dp.values()) if dp else 0
        qernel_data["critical_path_length"] = critical_path_length

        logger.debug(
            "CriticalPathPass: critical path length = %d.", critical_path_length
        )
        return qernel_data


# ===========================================================================
# Pass 4: RefinedQIRPass
# ===========================================================================


class RefinedQIRPass(AnalysisPass):
    """Build the Refined QIR – a weighted qubit interaction graph.

    Per the QOS paper (§5.1), the Refined QIR is an *undirected, weighted*
    graph where:

    * **Vertices** are logical qubit indices.
    * **Edge weight** ``w(qi, qj)`` is the number of 2-qubit gates that
      involve both qubit ``qi`` and qubit ``qj``.

    This graph is used by the Optimizer to identify:

    * **Hotspot qubits** – high-degree vertices (candidates for Frozen Qubit
      removal).
    * **Circuit cutting opportunities** – edges with weight 1 (a single gate
      is the sole connection between two partitions).

    Added keys
    ----------
    ``"refined_qir_edges"``:
        ``dict[str, int]`` where each key is ``"qi,qj"`` with ``qi < qj``
        and the value is the edge weight.
    """

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        gates: List[Dict[str, Any]] = qernel_data.get("gates", [])

        edge_weights: Dict[str, int] = defaultdict(int)

        for gate in gates:
            all_qubits = gate["control_qubits"] + gate["target_qubits"]
            if len(all_qubits) < 2:
                continue  # 1-qubit or 0-qubit gate → no interaction edge.

            # For 2-qubit gates the pair is (all_qubits[0], all_qubits[1]).
            # For 3-qubit gates (CCX) we generate all C(3,2)=3 pairs.
            unique_qubits = sorted(set(all_qubits))
            for i, qi in enumerate(unique_qubits):
                for qj in unique_qubits[i + 1 :]:
                    edge_key = f"{qi},{qj}"
                    edge_weights[edge_key] += 1

        qernel_data["refined_qir_edges"] = dict(edge_weights)

        logger.debug(
            "RefinedQIRPass: %d qubit-interaction edge(s) built.",
            len(edge_weights),
        )
        return qernel_data


# ===========================================================================
# Analyzer
# ===========================================================================


class Analyzer:
    """Frontend Analyzer – runs the full analysis pipeline over a Qernel dict.

    The analyzer owns an ordered list of :class:`AnalysisPass` objects.  Each
    pass receives the output of the previous one, allowing passes to depend on
    keys added by their predecessors.

    The default pipeline is::

        HotspotGatePass → EntanglementRatioPass → CriticalPathPass → RefinedQIRPass

    Parameters
    ----------
    None – uses the default pass pipeline.

    Examples
    --------
    ::

        from qos_engine.frontend.adapters.qiskit_adapter import QiskitAdapter
        from qos_engine.frontend.analyzer import Analyzer

        raw = QiskitAdapter().convert(my_circuit)
        qernel = Analyzer().analyze(raw)
        print(qernel["critical_path_length"])
        print(qernel["entanglement_ratio"])
    """

    def __init__(self) -> None:
        self._passes: List[AnalysisPass] = [
            HotspotGatePass(),
            EntanglementRatioPass(),
            CriticalPathPass(),
            RefinedQIRPass(),
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run all registered passes and return the enriched Qernel dict.

        Passes are executed in the order they were added.  The input dict is
        mutated in-place (copies are cheap for dicts of this size, and
        mutating lets passes share state efficiently).

        Parameters
        ----------
        raw_data:
            The raw Qernel dict as returned by any adapter's ``convert``
            method.

        Returns
        -------
        dict
            The same dict, extended with all analysis-pass output keys.

        Raises
        ------
        TypeError
            If *raw_data* is not a ``dict``.
        """
        if not isinstance(raw_data, dict):
            raise TypeError(
                f"Analyzer.analyze expects a dict, got {type(raw_data).__name__!r}."
            )

        qernel_data: Dict[str, Any] = raw_data
        for pass_obj in self._passes:
            pass_name = pass_obj.__class__.__name__
            logger.debug("Analyzer: running %s …", pass_name)
            qernel_data = pass_obj.run(qernel_data)

        return qernel_data

    def add_pass(self, p: AnalysisPass) -> None:
        """Append *p* to the end of the analysis pipeline.

        Parameters
        ----------
        p:
            An :class:`AnalysisPass` instance to append.

        Raises
        ------
        TypeError
            If *p* is not an :class:`AnalysisPass` instance.
        """
        if not isinstance(p, AnalysisPass):
            raise TypeError(
                f"add_pass expects an AnalysisPass, got {type(p).__name__!r}."
            )
        self._passes.append(p)
        logger.debug("Analyzer: registered pass %s.", p.__class__.__name__)
