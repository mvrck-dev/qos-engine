"""Quantum error mitigation: SPAM readout confusion inversion and Zero-Noise Extrapolation (ZNE)."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qos_engine.virtualizer.hal import CalibrationData


class ReadoutMitigator:
    """Mitigate measurement SPAM errors using per-qubit confusion matrix tensor inversion.

    Given symmetric or asymmetric per-qubit readout error probabilities
    ``e_q`` from :class:`~qos_engine.virtualizer.hal.CalibrationData`, builds the
    joint $2^n \\times 2^n$ assignment matrix $M = \\bigotimes_q M_q$, solves
    $M^{-1} p_{\\text{raw}}$, and projects onto the probability simplex.
    """

    @staticmethod
    def _single_qubit_matrix(err_0_to_1: float, err_1_to_0: float) -> np.ndarray:
        e0 = min(max(float(err_0_to_1), 0.0), 0.49)
        e1 = min(max(float(err_1_to_0), 0.0), 0.49)
        return np.array([[1.0 - e0, e1], [e0, 1.0 - e1]], dtype=float)

    def build_assignment_matrix(self, readout_errors: Sequence[float]) -> np.ndarray:
        """Construct the $2^n \\times 2^n$ readout confusion matrix."""
        if not readout_errors:
            raise ValueError("readout_errors must not be empty")
        if len(readout_errors) > 10:
            raise ValueError("Tensor matrix inversion supports up to 10 qubits; use marginalized mitigation beyond 10")
        mat = np.array([[1.0]], dtype=float)
        for err in readout_errors:
            mat = np.kron(mat, self._single_qubit_matrix(err, err))
        return mat

    def mitigate(
        self,
        counts: Dict[str, int],
        calibration: CalibrationData,
        physical_qubits: Sequence[int] | None = None,
    ) -> Dict[str, float]:
        """Return a simplex-projected mitigated probability distribution."""
        if not counts:
            return {}
        sample_key = next(iter(counts))
        width = len(sample_key)
        qubits = list(physical_qubits) if physical_qubits is not None else list(range(width))
        if len(qubits) != width:
            raise ValueError(f"Expected {width} physical qubit indices, got {len(qubits)}")

        errors = [
            float(calibration.readout_errors[q]) if q < len(calibration.readout_errors) else 0.0
            for q in qubits
        ]
        m_full = self.build_assignment_matrix(errors)
        m_inv = np.linalg.pinv(m_full)

        dim = 2 ** width
        total = float(sum(counts.values()))
        raw_vec = np.zeros(dim, dtype=float)
        for bits, cnt in counts.items():
            if len(bits) != width:
                raise ValueError(f"Inconsistent bitstring length '{bits}' vs expected {width}")
            raw_vec[int(bits, 2)] += float(cnt) / max(total, 1.0)

        mitigated = m_inv @ raw_vec
        # Clip negative quasi-probabilities and re-normalize onto simplex
        clipped = np.maximum(mitigated, 0.0)
        s = float(clipped.sum())
        if s <= 0.0:
            clipped = raw_vec
            s = float(clipped.sum())
        normalized = clipped / s
        return {
            format(idx, f"0{width}b"): float(prob)
            for idx, prob in enumerate(normalized)
            if prob > 1e-12
        }


class ZeroNoiseExtrapolator:
    """Zero-Noise Extrapolation (ZNE) via global unitary folding and polynomial extrapolation."""

    @staticmethod
    def fold_circuit(circuit: QuantumCircuit, scale_factor: int) -> QuantumCircuit:
        """Scale unitary depth by an odd factor ``scale_factor = 2k + 1`` using ``U -> U (U^dagger U)^k``.

        Measurements and classical operations are stripped before folding and re-appended.
        """
        if scale_factor < 1 or scale_factor % 2 == 0:
            raise ValueError("scale_factor must be a positive odd integer (1, 3, 5, ...)")
        if scale_factor == 1:
            return circuit.copy()

        unitary_part = QuantumCircuit(*circuit.qregs)
        meas_ops = []
        for instr in circuit.data:
            if instr.operation.name in {"measure", "reset"}:
                meas_ops.append(instr)
            elif instr.operation.name != "barrier":
                unitary_part.append(instr.operation, instr.qubits)

        inv_part = unitary_part.inverse()
        folded = QuantumCircuit(*circuit.qregs, *circuit.cregs)
        folded.compose(unitary_part, inplace=True)
        repeats = (scale_factor - 1) // 2
        for _ in range(repeats):
            folded.compose(inv_part, inplace=True)
            folded.compose(unitary_part, inplace=True)
        for instr in meas_ops:
            folded.append(instr.operation, instr.qubits, instr.clbits)
        return folded

    @staticmethod
    def extrapolate(
        scale_factors: Sequence[float],
        expectations: Sequence[float],
        order: int = 1,
    ) -> float:
        """Extrapolate noisy expectation values back to the zero-noise limit ``lambda -> 0``."""
        if len(scale_factors) != len(expectations) or len(scale_factors) < 2:
            raise ValueError("Need at least two (scale_factor, expectation) pairs of equal length")
        deg = min(order, len(scale_factors) - 1)
        coeffs = np.polyfit(np.asarray(scale_factors, dtype=float), np.asarray(expectations, dtype=float), deg=deg)
        return float(np.polyval(coeffs, 0.0))
