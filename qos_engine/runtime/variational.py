"""Variational quantum circuit parameter-sweep runner with optional readout mitigation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from qiskit import QuantumCircuit

from qos_engine.runtime.mitigator import ReadoutMitigator
from qos_engine.virtualizer.hal import QuantumBackend


@dataclass
class VariationalPointResult:
    """Outcome of executing one parameter binding in a variational sweep."""

    parameters: Dict[str, float]
    expectation_z_parity: float
    raw_counts: Dict[str, int]
    mitigated_probs: Dict[str, float]


def z_parity_expectation(probs_or_counts: Dict[str, float] | Dict[str, int]) -> float:
    """Compute global $\\langle Z^{\\otimes n}\\rangle$ expectation from counts or probabilities."""
    total = float(sum(probs_or_counts.values()))
    if total <= 0.0:
        return 0.0
    exp = 0.0
    for bits, val in probs_or_counts.items():
        parity = -1.0 if (bits.count("1") % 2 == 1) else 1.0
        exp += parity * (float(val) / total)
    return exp


class VariationalBatchRunner:
    """Bind parameter sets across a template QuantumCircuit and evaluate expectations on a backend."""

    def __init__(self, backend: QuantumBackend, use_readout_mitigation: bool = True) -> None:
        self._backend = backend
        self._mitigator: Optional[ReadoutMitigator] = ReadoutMitigator() if use_readout_mitigation else None

    def run_sweep(
        self,
        template: QuantumCircuit,
        param_grid: Sequence[Dict[str, float]],
        shots: int = 1024,
        optimization_level: int = 2,
    ) -> List[VariationalPointResult]:
        """Bind each parameter map in ``param_grid``, transpile, execute, and compute expectations."""
        if shots <= 0:
            raise ValueError("shots must be positive")
        if not param_grid:
            return []

        cal = self._backend.get_calibration_data()
        param_by_name = {p.name: p for p in template.parameters}
        results: List[VariationalPointResult] = []

        for binding in param_grid:
            resolved = {}
            for pname, pval in binding.items():
                if pname not in param_by_name:
                    raise ValueError(f"Unknown template parameter '{pname}'")
                resolved[param_by_name[pname]] = float(pval)

            bound = template.assign_parameters(resolved, inplace=False)
            if bound.num_clbits == 0:
                bound.measure_all()

            physical = self._backend.transpile(bound, optimization_level=optimization_level)
            counts = self._backend.execute(physical, shots=shots)

            if self._mitigator is not None:
                width = len(next(iter(counts)))
                phys_qs = sorted(physical.logical_to_physical.values())[:width]
                mitigated = self._mitigator.mitigate(counts, cal, physical_qubits=phys_qs)
                exp_val = z_parity_expectation(mitigated)
            else:
                total = float(sum(counts.values()))
                mitigated = {b: c / max(total, 1.0) for b, c in counts.items()}
                exp_val = z_parity_expectation(counts)

            results.append(
                VariationalPointResult(
                    parameters=dict(binding),
                    expectation_z_parity=exp_val,
                    raw_counts=counts,
                    mitigated_probs=mitigated,
                )
            )
        return results
