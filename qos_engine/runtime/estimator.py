"""
qos_engine.runtime.estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Fidelity Estimator — QOS paper Section 8.1.

Predicts the fidelity of executing a Qernel on a specific QPU *before*
scheduling, using only static hardware calibration data.

Fidelity model
--------------
The overall fidelity is decomposed into three independent multiplicative
contributions (see §8.1):

    F_total = F_readout × F_gate × F_decoherence

where:

    F_readout      = Π_{i ∈ qubits} (1 - ε_readout_i)
    F_gate         = Π_{g ∈ gates}  (1 - ε_gate_g)
    F_decoherence  = Π_{i ∈ qubits} exp(-t_exec / T2_i)

The dominant error source is reported as whichever of the three
contributions is lowest (i.e., causes the most fidelity reduction).
"""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class FidelityEstimate:
    """Fidelity prediction for one (Qernel, QPU) pair.

    Attributes
    ----------
    qernel_id:
        Unique identifier of the Qernel being estimated.
    backend_name:
        Name of the QPU this estimate targets.
    estimated_fidelity:
        Overall predicted circuit fidelity, in [0, 1].
    confidence:
        Confidence score of the estimate, in [0, 1].  Currently set to 1.0
        for the analytic model; a regression model would produce <1.0.
    dominant_error_source:
        Which contribution is the largest source of fidelity loss —
        one of ``'readout'``, ``'gate'``, or ``'decoherence'``.
    readout_fidelity:
        The readout-error multiplicative contribution, in [0, 1].
    gate_fidelity:
        The gate-error multiplicative contribution, in [0, 1].
    decoherence_fidelity:
        The decoherence multiplicative contribution, in [0, 1].
    """

    qernel_id: str
    backend_name: str
    estimated_fidelity: float
    confidence: float
    dominant_error_source: str          # 'readout' | 'gate' | 'decoherence'
    readout_fidelity: float = 1.0
    gate_fidelity: float = 1.0
    decoherence_fidelity: float = 1.0


# ---------------------------------------------------------------------------
# CalibrationData protocol
# ---------------------------------------------------------------------------
# The Estimator is designed to work with *any* object that exposes the
# following attributes/methods.  This keeps the class decoupled from the
# concrete HAL implementation that lives in qos_engine.virtualizer.hal.
#
# Expected interface (duck-typed):
#
#   calibration.readout_error(physical_qubit: int) -> float
#       Single-qubit readout error rate in [0, 1].
#
#   calibration.gate_error(gate_name: str, qubits: List[int]) -> float
#       Error rate for a specific gate on a set of physical qubits.
#       ``qubits`` may be a single element (1Q gate) or two elements (2Q gate).
#
#   calibration.t2(physical_qubit: int) -> float
#       T2 coherence time in nanoseconds.
#
#   calibration.gate_duration(gate_name: str, qubits: List[int]) -> float
#       Gate duration in nanoseconds.
#
#   calibration.basis_gates -> List[str]
#       Gates natively supported by this backend.


# ---------------------------------------------------------------------------
# Core Estimator
# ---------------------------------------------------------------------------

class Estimator:
    """Estimates circuit fidelity from hardware calibration data.

    The estimate is performed by factoring the overall fidelity into three
    independent multiplicative terms: readout errors, gate errors, and
    decoherence (T2).  The class is stateless — every call to
    :meth:`estimate` is independent.

    Parameters
    ----------
    default_t2_ns:
        Fallback T2 value (nanoseconds) used when a qubit's T2 is not
        available in the calibration data.
    default_gate_duration_ns:
        Fallback gate duration (nanoseconds) used when a gate's duration is
        not available in the calibration data.
    """

    # Default gate durations (ns) for common superconducting gates when
    # calibration data does not include them.
    _FALLBACK_GATE_DURATIONS_NS: Dict[str, float] = {
        "cx":  300.0,
        "cz":  300.0,
        "ecr": 350.0,
        "sx":   50.0,
        "x":    50.0,
        "rz":    0.0,   # virtual gate — no duration
        "h":    50.0,
        "t":    50.0,
        "s":    50.0,
        "id":    0.0,
        "measure": 1000.0,
        "reset":   1000.0,
    }

    def __init__(
        self,
        default_t2_ns: float = 100_000.0,
        default_gate_duration_ns: float = 100.0,
    ) -> None:
        self._default_t2_ns = default_t2_ns
        self._default_gate_duration_ns = default_gate_duration_ns

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate(
        self,
        qernel_data: Dict[str, Any],
        calibration: Any,
        layout: Dict[int, int],
    ) -> FidelityEstimate:
        """Estimate fidelity for a single (Qernel, QPU, layout) triple.

        Parameters
        ----------
        qernel_data:
            Dictionary representation of a Qernel.  Expected keys:

            * ``"id"`` *(str)* — unique Qernel identifier.
            * ``"gate_count"`` *(Dict[str, int])* — ``{gate_name: count}``,
              e.g. ``{"cx": 5, "sx": 10, "measure": 3}``.
            * ``"num_qubits"`` *(int)* — number of logical qubits.

            Optional keys (used for decoherence estimation):

            * ``"execution_time_ns"`` *(float)* — pre-computed total circuit
              execution time.  When absent, the time is inferred from the
              gate counts and calibration data.
        calibration:
            Hardware calibration object — see the protocol description at
            the top of this module.
        layout:
            Mapping ``{logical_qubit → physical_qubit}``.

        Returns
        -------
        FidelityEstimate
            Fully populated estimate struct.
        """
        qernel_id: str = str(qernel_data.get("id", "unknown"))
        backend_name: str = getattr(calibration, "backend_name", "unknown")

        gate_count: Dict[str, int] = qernel_data.get("gate_count", {})
        used_physical: List[int] = sorted(layout.values())

        # --- Execution time -------------------------------------------
        exec_time_ns: float = qernel_data.get(
            "execution_time_ns",
            self._infer_execution_time_ns(gate_count, used_physical, calibration),
        )

        # --- Three fidelity factors -----------------------------------
        f_readout = self._readout_fidelity(used_physical, calibration)
        f_gate = self._gate_fidelity(gate_count, used_physical, calibration)
        f_decoherence = self._decoherence_fidelity(
            exec_time_ns, used_physical, calibration
        )

        f_total: float = f_readout * f_gate * f_decoherence
        # Clamp due to floating-point rounding
        f_total = max(0.0, min(1.0, f_total))

        dominant = self._dominant_source(f_readout, f_gate, f_decoherence)

        logger.debug(
            "Estimate for qernel=%s backend=%s: "
            "F_readout=%.4f F_gate=%.4f F_decoherence=%.4f → F_total=%.4f",
            qernel_id, backend_name,
            f_readout, f_gate, f_decoherence, f_total,
        )

        return FidelityEstimate(
            qernel_id=qernel_id,
            backend_name=backend_name,
            estimated_fidelity=f_total,
            confidence=1.0,
            dominant_error_source=dominant,
            readout_fidelity=f_readout,
            gate_fidelity=f_gate,
            decoherence_fidelity=f_decoherence,
        )

    def estimate_across_backends(
        self,
        qernel_data: Dict[str, Any],
        backends: List[Any],
    ) -> List[FidelityEstimate]:
        """Estimate fidelity on every backend and return results best-first.

        For each backend the estimator constructs a trivial identity layout
        (logical qubit *i* → physical qubit *i*) and delegates to
        :meth:`estimate`.  When a backend exposes a pre-computed best layout
        (``backend.best_layout``) that is used instead.

        Parameters
        ----------
        qernel_data:
            Qernel dict — same format as :meth:`estimate`.
        backends:
            Iterable of backend/HAL objects.  Each must expose a
            ``calibration`` attribute satisfying the calibration protocol.

        Returns
        -------
        List[FidelityEstimate]
            Sorted descending by ``estimated_fidelity`` (best first).
        """
        results: List[FidelityEstimate] = []
        num_qubits: int = qernel_data.get("num_qubits", 1)

        for backend in backends:
            calibration = getattr(backend, "calibration", backend)
            layout: Dict[int, int] = {}

            # Prefer a pre-computed best layout if the backend knows one
            if hasattr(backend, "best_layout") and backend.best_layout:
                layout = dict(backend.best_layout)
            else:
                layout = {i: i for i in range(num_qubits)}

            try:
                estimate = self.estimate(qernel_data, calibration, layout)
            except Exception as exc:
                backend_name = getattr(calibration, "backend_name", str(backend))
                logger.warning(
                    "Estimation failed for backend '%s': %s", backend_name, exc
                )
                continue

            results.append(estimate)

        results.sort(key=lambda e: e.estimated_fidelity, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _readout_fidelity(
        self,
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Compute F_readout = Π_i (1 − ε_readout_i).

        Parameters
        ----------
        used_qubits:
            Physical qubit indices that are measured.
        calibration:
            Calibration data object.

        Returns
        -------
        float
            Readout fidelity contribution, in [0, 1].
        """
        fidelity = 1.0
        for qubit in used_qubits:
            try:
                error = float(calibration.readout_error(qubit))
            except Exception:
                error = 0.0     # assume perfect if data unavailable
            fidelity *= max(0.0, 1.0 - error)
        return fidelity

    def _gate_fidelity(
        self,
        gate_count: Dict[str, int],
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Compute F_gate = Π_g (1 − ε_gate_g)^count_g.

        For 2-qubit gates the average error over all pairs of adjacent
        physical qubits is used as a proxy when the exact connectivity is
        not encoded in the gate_count dict.

        Parameters
        ----------
        gate_count:
            Mapping from gate name to the number of times it appears.
        used_qubits:
            Physical qubits used by the circuit.
        calibration:
            Calibration data object.

        Returns
        -------
        float
            Gate-error fidelity contribution, in [0, 1].
        """
        fidelity = 1.0
        two_qubit_gates = {"cx", "cz", "ecr", "rzx", "rxx", "swap", "iswap", "cp"}

        for gate_name, count in gate_count.items():
            if count <= 0:
                continue

            gate_lower = gate_name.lower()

            # Skip non-error-producing operations
            if gate_lower in {"barrier", "snapshot", "id", "rz"}:
                continue

            try:
                if gate_lower in two_qubit_gates and len(used_qubits) >= 2:
                    # Average the 2Q gate error over adjacent qubit pairs as an
                    # approximation when the exact pairs are not known.
                    errors = self._average_2q_error(gate_lower, used_qubits, calibration)
                else:
                    errors = self._average_1q_error(gate_lower, used_qubits, calibration)
            except Exception:
                errors = 0.0

            fidelity *= max(0.0, 1.0 - errors) ** count

        return fidelity

    def _decoherence_fidelity(
        self,
        execution_time_ns: float,
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Compute F_decoherence = Π_i exp(−t_exec / T2_i).

        Parameters
        ----------
        execution_time_ns:
            Total circuit execution time in nanoseconds.
        used_qubits:
            Physical qubit indices.
        calibration:
            Calibration data object.

        Returns
        -------
        float
            Decoherence fidelity contribution, in [0, 1].
        """
        if execution_time_ns <= 0.0:
            return 1.0

        fidelity = 1.0
        for qubit in used_qubits:
            try:
                t2 = float(calibration.t2(qubit))
            except Exception:
                t2 = self._default_t2_ns
            if t2 <= 0.0:
                t2 = self._default_t2_ns
            fidelity *= math.exp(-execution_time_ns / t2)

        return max(0.0, fidelity)

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    def _infer_execution_time_ns(
        self,
        gate_count: Dict[str, int],
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Estimate total circuit duration from gate counts and calibration.

        This is a pessimistic serial approximation: all gates are assumed
        to run sequentially.  A proper critical-path analysis on the QIR
        DAG is done by the scheduler's :meth:`_estimate_execution_time`.

        Parameters
        ----------
        gate_count:
            Gate name → count mapping.
        used_qubits:
            Physical qubit indices (used to look up gate durations).
        calibration:
            Calibration data object.

        Returns
        -------
        float
            Approximate serial execution time in nanoseconds.
        """
        total_ns = 0.0
        ref_qubits = used_qubits[:2] if len(used_qubits) >= 2 else used_qubits

        for gate_name, count in gate_count.items():
            if count <= 0:
                continue
            try:
                dur = float(calibration.gate_duration(gate_name, ref_qubits))
            except Exception:
                dur = self._FALLBACK_GATE_DURATIONS_NS.get(
                    gate_name.lower(), self._default_gate_duration_ns
                )
            total_ns += dur * count

        return total_ns

    def _average_2q_error(
        self,
        gate_name: str,
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Return the mean 2-qubit gate error across all adjacent pairs."""
        errors: List[float] = []
        for i in range(len(used_qubits) - 1):
            pair = [used_qubits[i], used_qubits[i + 1]]
            try:
                errors.append(float(calibration.gate_error(gate_name, pair)))
            except Exception:
                pass
        return sum(errors) / len(errors) if errors else 0.01  # 1 % fallback

    def _average_1q_error(
        self,
        gate_name: str,
        used_qubits: List[int],
        calibration: Any,
    ) -> float:
        """Return the mean 1-qubit gate error across all used qubits."""
        errors: List[float] = []
        for qubit in used_qubits:
            try:
                errors.append(float(calibration.gate_error(gate_name, [qubit])))
            except Exception:
                pass
        return sum(errors) / len(errors) if errors else 0.001  # 0.1 % fallback

    @staticmethod
    def _dominant_source(
        f_readout: float,
        f_gate: float,
        f_decoherence: float,
    ) -> str:
        """Return the label of the contribution with the lowest fidelity."""
        sources: Dict[str, float] = {
            "readout": f_readout,
            "gate": f_gate,
            "decoherence": f_decoherence,
        }
        return min(sources, key=lambda k: sources[k])
