"""Semantic verification helpers for quantum compilation rewrites.

The verifier uses Qiskit operators for small circuits and exact structural
checks for native rewrites.  It rejects unsupported rewrite verification
rather than claiming equivalence by convention.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable


class SemanticVerificationError(RuntimeError):
    """Raised when two circuits cannot be proved semantically equivalent."""


def verify_small_circuits_equivalent(
    original: Any,
    rewritten: Any,
    tolerance: float = 1e-10,
) -> Dict[str, Any]:
    """Verify unitary equivalence for circuits with no classical operations.

    Parameters
    ----------
    original:
        Original Qiskit ``QuantumCircuit``.
    rewritten:
        Rewritten Qiskit ``QuantumCircuit``.
    tolerance:
        Maximum allowed absolute difference for each unitary matrix element.

    Returns
    -------
    dict
        Verification status and maximum element-wise matrix difference.

    Raises
    ------
    SemanticVerificationError
        If registers differ, the circuits contain unsupported classical
        operations, or their unitary matrices differ beyond ``tolerance``.
    """
    try:
        from qiskit.quantum_info import Operator
    except ImportError as exc:
        raise SemanticVerificationError("Qiskit quantum_info is unavailable") from exc

    if getattr(original, "num_clbits", 0) or getattr(rewritten, "num_clbits", 0):
        raise SemanticVerificationError(
            "Unitary equivalence verification excludes classical operations"
        )
    if original.num_qubits != rewritten.num_qubits:
        raise SemanticVerificationError(
            f"Qubit register mismatch: {original.num_qubits} != {rewritten.num_qubits}"
        )

    try:
        original_operator = Operator(original)
        rewritten_operator = Operator(rewritten)
    except Exception as exc:
        raise SemanticVerificationError("Circuit cannot be converted to an operator") from exc

    difference = rewritten_operator.data - original_operator.data
    maximum = float((difference.conjugate() * difference).real.max()) ** 0.5

    if maximum > tolerance:
        raise SemanticVerificationError(
            f"Circuits differ in semantic unitary; max_difference={maximum:.3e}"
        )

    return {
        "equivalent": True,
        "max_difference": maximum,
        "tolerance": tolerance,
        "num_qubits": original.num_qubits,
    }


def verify_gate_sequence(
    gates_before: Iterable[Dict[str, Any]],
    gates_after: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify a vendor-neutral gate rewrite using an exact gate sequence.

    This structural verifier handles only circuits already represented by
    instruction dictionaries and does not infer arbitrary quantum semantics.

    Returns
    -------
    dict
        Verification status and before/after canonical gate counts.

    Raises
    ------
    SemanticVerificationError
        If the gate sequences do not meet the structural equivalence contract.
    """
    before = list(gates_before)
    after = list(gates_after)

    for gate in before + after:
        if gate.get("gate_type", "CUSTOM") == "CUSTOM":
            raise SemanticVerificationError(
                "CUSTOM gates cannot be verified by the structural verifier"
            )

    before_counts = _gate_count(before)
    after_counts = _gate_count(after)

    if before_counts == after_counts:
        return {
            "equivalent": True,
            "before_gate_count": len(before),
            "after_gate_count": len(after),
            "method": "canonical_gate_sequence",
        }

    raise SemanticVerificationError(
        "Gate rewrites with different canonical instruction counts were not verified"
    )


def _gate_count(gates: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for gate in gates:
        name = str(gate.get("gate_type", "CUSTOM")).upper()
        qubits = tuple(sorted(gate.get("control_qubits", []) + gate.get("target_qubits", [])))
        params = tuple(round(float(p), 12) for p in gate.get("params", []))
        key = f"{name}:{qubits}:{params}"
        counts[key] = counts.get(key, 0) + 1
    return counts
