import pytest
from qos_engine.parser import QASMParser
from qos_engine.main import QOSEngine


def test_parser_valid():
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0], q[1];'
    p = QASMParser(qasm)
    assert p.profile()['num_qubits'] == 2

def test_parser_invalid():
    with pytest.raises(ValueError):
        QASMParser("INVALID QASM CODE")

def test_qos_engine_compile():
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'

    qernel = QOSEngine().compile(qasm)

    assert qernel["num_qubits"] == 2
    assert qernel["gate_count"] == {"h": 1, "cx": 1}
    assert qernel["entanglement_ratio"] == 0.5
