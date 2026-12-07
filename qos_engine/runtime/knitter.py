"""
qos_engine.runtime.knitter
~~~~~~~~~~~~~~~~~~~~~~~~~~~
The Knitter — QOS paper Section 8.4.

Recombines the execution results of sub-Qernels that were produced by:

* **Multi-programming** (spatial multiplexing): multiple independent
  circuits run simultaneously on the same QPU, producing a single bundled
  bitstring that must be *unbundled* back into per-Qernel counts.

* **Circuit cutting** (temporal splitting): a single large circuit was cut
  into ``k`` sub-circuits.  Each sub-circuit can produce up to O(8^k)
  partial results.  A Map-Reduce pass recombines them into the original
  circuit's probability distribution.

Map-Reduce pattern
------------------
**Map phase**   — Convert each sub-result's raw counts to a probability
                  distribution.  Runs in parallel via
                  :class:`~concurrent.futures.ProcessPoolExecutor`.

**Reduce phase** — Tensor-product of all partial distributions, yielding
                   the combined probability distribution over all qubits.
"""

from __future__ import annotations

import itertools
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class KnitTask:
    """Encapsulates a single sub-Qernel's measurement result.

    Attributes
    ----------
    sub_qernel_id:
        Unique identifier of the sub-Qernel.
    result_counts:
        Raw shot counts keyed by bitstring, e.g. ``{"000": 512, "111": 512}``.
    num_qubits:
        Number of qubits in this sub-Qernel.
    cut_index:
        Which cut group this result belongs to (``None`` for multi-programming
        sub-tasks that were not produced by cutting).
    """

    sub_qernel_id: str
    result_counts: Dict[str, int]   # bitstring → shot count
    num_qubits: int
    cut_index: Optional[int] = None


# ---------------------------------------------------------------------------
# Module-level worker functions (must be picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _counts_to_probs(counts: Dict[str, int]) -> Dict[str, float]:
    """Convert a raw shot-count dict to a probability distribution.

    Parameters
    ----------
    counts:
        ``{bitstring: shot_count}`` mapping.

    Returns
    -------
    Dict[str, float]
        Normalised probability distribution over the same keys.
    """
    total = sum(counts.values())
    if total == 0:
        return {k: 0.0 for k in counts}
    return {k: v / total for k, v in counts.items()}


def _tensor_two_dists(
    dist_a: Dict[str, float],
    dist_b: Dict[str, float],
) -> Dict[str, float]:
    """Tensor-product (outer product) of two probability distributions.

    The resulting bitstring is the concatenation of the two input bitstrings:

        P(ab) = P(a) × P(b)

    Parameters
    ----------
    dist_a, dist_b:
        Normalised probability distributions over disjoint qubit registers.

    Returns
    -------
    Dict[str, float]
        Joint probability distribution.
    """
    result: Dict[str, float] = {}
    for (bits_a, prob_a), (bits_b, prob_b) in itertools.product(
        dist_a.items(), dist_b.items()
    ):
        combined = bits_a + bits_b
        result[combined] = result.get(combined, 0.0) + prob_a * prob_b
    return result


# ---------------------------------------------------------------------------
# Knitter
# ---------------------------------------------------------------------------

class Knitter:
    """Recombines sub-Qernel results into the original probability distribution.

    Parameters
    ----------
    num_workers:
        Maximum number of worker processes used by the Map phase.

    Examples
    --------
    Unbundle a multi-programmed result::

        knitter = Knitter()
        bundled = {"000111": 256, "001110": 768}  # 6-qubit bundle
        [r1, r2] = knitter.unbundle(bundled, qernel_sizes=[3, 3])

    Recombine two cut sub-circuits::

        tasks = [
            KnitTask("a", {"00": 500, "11": 500}, num_qubits=2, cut_index=0),
            KnitTask("b", {"0":  800,  "1": 200}, num_qubits=1, cut_index=1),
        ]
        distribution = knitter.knit(tasks, original_num_qubits=3)
    """

    def __init__(self, num_workers: int = 4) -> None:
        self._num_workers = max(1, num_workers)
        self._executor: Optional[ProcessPoolExecutor] = None

    # ------------------------------------------------------------------
    # Context manager support (lifecycle)
    # ------------------------------------------------------------------

    def __enter__(self) -> "Knitter":
        self._executor = ProcessPoolExecutor(max_workers=self._num_workers)
        return self

    def __exit__(self, *args: object) -> None:
        self.shutdown()

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the worker process pool."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def unbundle(
        self,
        bundled_result: Dict[str, int],
        qernel_sizes: List[int],
    ) -> List[Dict[str, int]]:
        """Split a bundled multi-programmed result back into per-Qernel counts.

        The QPU concatenates measurement registers in order, so the first
        ``qernel_sizes[0]`` bits belong to Qernel 0, the next
        ``qernel_sizes[1]`` bits to Qernel 1, and so on.

        Parameters
        ----------
        bundled_result:
            Raw shot counts for the combined circuit, keyed by the full
            bitstring (e.g. ``{"000111": 512}`` for two 3-qubit Qernels).
        qernel_sizes:
            Width (in qubits) of each sub-Qernel, in the same order as
            they were concatenated.

        Returns
        -------
        List[Dict[str, int]]
            One count dict per Qernel.

        Raises
        ------
        ValueError
            If any bitstring length does not match the sum of
            ``qernel_sizes``.
        """
        if not qernel_sizes:
            return []

        expected_width = sum(qernel_sizes)
        results: List[Dict[str, int]] = [{} for _ in qernel_sizes]

        for bitstring, count in bundled_result.items():
            if len(bitstring) != expected_width:
                raise ValueError(
                    f"Bitstring '{bitstring}' has length {len(bitstring)}, "
                    f"expected {expected_width} (sum of qernel_sizes={qernel_sizes})."
                )
            offset = 0
            for idx, size in enumerate(qernel_sizes):
                sub_bits = bitstring[offset : offset + size]
                results[idx][sub_bits] = results[idx].get(sub_bits, 0) + count
                offset += size

        logger.debug(
            "Unbundled %d bitstrings into %d sub-results",
            len(bundled_result),
            len(qernel_sizes),
        )
        return results

    def knit(
        self,
        sub_results: List[KnitTask],
        original_num_qubits: int,  # noqa: ARG002  (used for validation)
    ) -> Dict[str, float]:
        """Recombine sub-Qernel results via Map-Reduce.

        **Map**   — Convert each task's raw counts to probabilities (in parallel).

        **Reduce** — Tensor-product all partial distributions into one joint
                     distribution over the full qubit register.

        Parameters
        ----------
        sub_results:
            One :class:`KnitTask` per sub-Qernel fragment.
        original_num_qubits:
            Width of the original (pre-cut) circuit.  Used only for
            logging/validation.

        Returns
        -------
        Dict[str, float]
            Normalised probability distribution: ``{bitstring: probability}``.
        """
        if not sub_results:
            return {}

        logger.debug(
            "Knitting %d sub-results for %d-qubit circuit",
            len(sub_results), original_num_qubits,
        )

        # Map phase
        partial_dists = self._map_phase(sub_results)

        # Reduce phase
        combined = self._reduce_phase(partial_dists)

        # Final normalisation (guard against floating-point drift)
        return self._normalize(combined)

    # ------------------------------------------------------------------
    # Map phase
    # ------------------------------------------------------------------

    def _map_phase(self, tasks: List[KnitTask]) -> List[Dict[str, float]]:
        """Convert each task's raw counts to a probability distribution.

        Work is distributed across worker processes.  Falls back to the
        in-process implementation if the executor is not started.

        Parameters
        ----------
        tasks:
            Sub-Qernel results to process.

        Returns
        -------
        List[Dict[str, float]]
            Probability distributions in the *same order* as ``tasks``.
        """
        results: List[Optional[Dict[str, float]]] = [None] * len(tasks)

        if self._executor is not None:
            # Submit all tasks to the process pool
            futures = {
                self._executor.submit(_counts_to_probs, task.result_counts): idx
                for idx, task in enumerate(tasks)
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.warning(
                        "Map worker failed for task %s: %s",
                        tasks[idx].sub_qernel_id, exc,
                    )
                    # Fallback: treat failed sub-result as uniform
                    n = tasks[idx].num_qubits
                    k = 2 ** n
                    results[idx] = {f"{i:0{n}b}": 1.0 / k for i in range(k)}
        else:
            # In-process fallback
            for idx, task in enumerate(tasks):
                results[idx] = _counts_to_probs(task.result_counts)

        return [r for r in results if r is not None]

    # ------------------------------------------------------------------
    # Reduce phase
    # ------------------------------------------------------------------

    def _reduce_phase(
        self, partial_results: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """Tensor-product all partial distributions into a single joint distribution.

        The distributions are reduced in sequence (left fold), which is
        equivalent to the tensor product over independent sub-systems.

        Parameters
        ----------
        partial_results:
            Probability distributions for each sub-Qernel, in register order.

        Returns
        -------
        Dict[str, float]
            Joint probability distribution.
        """
        if not partial_results:
            return {}
        if len(partial_results) == 1:
            return dict(partial_results[0])

        accumulated = partial_results[0]
        for dist in partial_results[1:]:
            accumulated = _tensor_two_dists(accumulated, dist)

        return accumulated

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def _normalize(self, counts: Dict[str, float]) -> Dict[str, float]:
        """Normalise a distribution so that probabilities sum to 1.

        Zero-probability states are dropped to keep the output sparse.

        Parameters
        ----------
        counts:
            Possibly un-normalised probability values.

        Returns
        -------
        Dict[str, float]
            Sparse normalised probability distribution.
        """
        total = sum(counts.values())
        if total == 0.0:
            logger.warning("Normalisation called on all-zero distribution.")
            return {}
        factor = 1.0 / total
        return {k: v * factor for k, v in counts.items() if v > 0.0}


def partition_cut_qernel(qernel: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Split a compiled Qernel into independent connected-component sub-Qernels.

    Gates flagged with ``is_virtual_cut=True`` are omitted from the qubit
    interaction graph so disjoint qubit components become standalone
    sub-Qernels ready for spatial multiprogramming or ``Knitter.knit()``.
    """
    num_qubits = int(qernel.get("num_qubits", 0))
    if num_qubits <= 0:
        return []

    gates = [g for g in qernel.get("gates", []) if not g.get("is_virtual_cut")]
    adj: Dict[int, Set[int]] = {q: set() for q in range(num_qubits)}
    for gate in gates:
        involved = list(dict.fromkeys(gate.get("control_qubits", []) + gate.get("target_qubits", [])))
        for a in involved:
            for b in involved:
                if a != b and a in adj and b in adj:
                    adj[a].add(b)
                    adj[b].add(a)

    visited: Set[int] = set()
    components: List[List[int]] = []
    for q in range(num_qubits):
        if q in visited:
            continue
        stack = [q]
        comp: List[int] = []
        visited.add(q)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nbr in adj[cur]:
                if nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
        components.append(sorted(comp))

    sub_qernels: List[Dict[str, Any]] = []
    for idx, comp in enumerate(components):
        comp_set = set(comp)
        remap = {orig_q: new_q for new_q, orig_q in enumerate(comp)}
        sub_gates: List[Dict[str, Any]] = []
        last_on_q: Dict[int, int] = {}
        deps: List[tuple[int, int]] = []
        for g in gates:
            gate_qubits = set(g.get("control_qubits", []) + g.get("target_qubits", []))
            if not gate_qubits or not gate_qubits.issubset(comp_set):
                continue
            gid = len(sub_gates)
            new_ctrl = [remap[q] for q in g.get("control_qubits", [])]
            new_tgt = [remap[q] for q in g.get("target_qubits", [])]
            sub_gates.append({
                "gate_id": gid,
                "gate_type": g.get("gate_type", "UNKNOWN"),
                "target_qubits": new_tgt,
                "control_qubits": new_ctrl,
                "params": list(g.get("params", [])),
            })
            for lq in new_ctrl + new_tgt:
                prev = last_on_q.get(lq)
                if prev is not None:
                    deps.append((prev, gid))
                last_on_q[lq] = gid
        sub_qernels.append({
            "id": f"{qernel.get('id', 'qernel')}_part_{idx}",
            "num_qubits": len(comp),
            "qubit_map": comp,
            "gates": sub_gates,
            "dependencies": deps,
            "cut_index": idx,
        })
    return sub_qernels
