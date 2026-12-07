"""Parser, adapter, analyzer, and optimizer tests."""

from __future__ import annotations

import pytest
from qiskit import QuantumCircuit

from qos_engine import QOSEngine
from qos_engine.frontend.adapters.openqasm_adapter import OpenQASMAdapter
from qos_engine.frontend.adapters.pennylane_adapter import PennyLaneAdapter
from qos_engine.frontend.adapters.qiskit_adapter import QiskitAdapter
from qos_engine.frontend.analyzer import Analyzer
from qos_engine.optimizer.passes import (
    CircuitCutterPass,
    FrozenQubitsPass,
    GateCancellationPass,
    OptimizerPipeline,
)


def test_openqasm2_and_file_conversion(tmp_path):
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
    adapter = OpenQASMAdapter()
    assert adapter.validate_qasm(qasm) is True

    qernel = adapter.convert(qasm)
    assert qernel["num_qubits"] == 2
    assert [g["gate_type"] for g in qernel["gates"]] == ["H", "CX"]

    qasm_file = tmp_path / "bell.qasm"
    qasm_file.write_text(qasm, encoding="utf-8")
    from_file = adapter.convert_file(str(qasm_file))
    assert from_file["gates"] == qernel["gates"]

    with pytest.raises(FileNotFoundError):
        adapter.convert_file(str(tmp_path / "missing.qasm"))


def test_openqasm3_real_import():
    qasm3 = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    h q[0];
    cx q[0], q[1];
    """
    qernel = OpenQASMAdapter(strict_qasm3=True).convert(qasm3)
    assert qernel["num_qubits"] == 2
    assert [g["gate_type"] for g in qernel["gates"]] == ["H", "CX"]


def test_malformed_openqasm_raises_value_error():
    adapter = OpenQASMAdapter()
    assert adapter.validate_qasm("not valid qasm") is False
    with pytest.raises(ValueError):
        adapter.convert("OPENQASM 2.0; invalid syntax %%%")


def test_qiskit_adapter_control_target_and_unknown():
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.sdg(0)
    qc.tdg(1)
    qc.ccx(0, 1, 2)
    qc.measure(0, 0)

    qernel = QiskitAdapter().convert(qc)
    types = [g["gate_type"] for g in qernel["gates"]]
    assert "S_DG" in types
    assert "T_DG" in types
    ccx = next(g for g in qernel["gates"] if g["gate_type"] == "CCX")
    assert ccx["control_qubits"] == [0, 1]
    assert ccx["target_qubits"] == [2]


def test_pennylane_unavailable_gracefully():
    pl = PennyLaneAdapter()
    if not pl.is_available():
        with pytest.raises(RuntimeError):
            pl.convert_tape(None)


def test_analyzer_metrics_and_inverse_cancellation():
    qc = QuantumCircuit(3)
    qc.s(0)
    qc.sdg(0)
    qc.t(1)
    qc.tdg(1)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)

    qernel = QOSEngine().compile_circuit(qc, optimization_budget=2)
    assert qernel["num_qubits"] == 3
    assert qernel["gate_count"].get("s", 0) == 0
    assert qernel["gate_count"].get("t", 0) == 0
    assert qernel["critical_path_length"] >= 3
    assert "refined_qir_edges" in qernel


def test_frozen_qubits_and_circuit_cutter_passes():
    # Build a synthetic analyzed qernel with a weight-5 hotspot edge and weight-1 cut edge
    qernel = {
        "num_qubits": 3,
        "gates": [
            {"gate_id": 0, "gate_type": "CX", "control_qubits": [0], "target_qubits": [1], "params": []},
            {"gate_id": 1, "gate_type": "CX", "control_qubits": [1], "target_qubits": [2], "params": []},
        ],
        "dependencies": [(0, 1)],
        "refined_qir_edges": {"0,1": 5, "1,2": 1},
    }
    frozen = FrozenQubitsPass(degree_threshold=4, budget=1).run(qernel)
    assert frozen["frozen_qubits"] == [1]
    assert frozen["gates"] == []

    cut = CircuitCutterPass(budget=1).run(qernel)
    assert cut["num_cuts"] == 1
    assert cut["cut_gate_ids"] == [1]

    cancelled = GateCancellationPass().run({
        "num_qubits": 1,
        "gates": [
            {"gate_id": 0, "gate_type": "S", "target_qubits": [0], "control_qubits": [], "params": []},
            {"gate_id": 1, "gate_type": "S_DG", "target_qubits": [0], "control_qubits": [], "params": []},
        ],
        "dependencies": [(0, 1)],
    })
    assert cancelled["gates"] == []
    assert OptimizerPipeline(optimization_budget=0).run(cancelled)["gates"] == []
