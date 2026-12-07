import pytest
from qiskit import QuantumCircuit

from qos_engine import QOSEngine
from qos_engine.verification import (
    SemanticVerificationError,
    verify_small_circuits_equivalent,
)


def test_execution_requires_explicit_backend():
    engine = QOSEngine()

    with pytest.raises(RuntimeError, match="explicit real QuantumBackend"):
        engine.execute(
            'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; h q[0];',
            shots=16,
        )


def test_real_backend_adapter_accepts_explicit_backend_object():
    from qos_engine import IBMRuntimeBackend

    class HardwareBackend:
        name = "ibm_heron_test"
        num_qubits = 3
        coupling_map = None

    adapter = IBMRuntimeBackend.from_backend(HardwareBackend())

    assert adapter.get_backend_name() == "ibm_heron_test"
    assert adapter.get_num_qubits() == 3


def test_semantic_verifier_accepts_equivalent_circuit():
    original = QuantumCircuit(1)
    original.h(0)
    original.h(0)

    rewritten = QuantumCircuit(1)

    result = verify_small_circuits_equivalent(original, rewritten)

    assert result["equivalent"] is True


def test_semantic_verifier_rejects_different_unitary():
    original = QuantumCircuit(1)
    original.x(0)

    rewritten = QuantumCircuit(1)

    with pytest.raises(SemanticVerificationError):
        verify_small_circuits_equivalent(original, rewritten)
