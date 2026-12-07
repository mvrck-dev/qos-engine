from qos_engine.frontend.adapters.qiskit_adapter import QiskitAdapter
from qos_engine.frontend.analyzer import Analyzer
from qos_engine.optimizer.passes import OptimizerPipeline


def test_vendor_neutral_compile_pipeline():
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)

    raw = QiskitAdapter().convert(circuit)
    analyzed = Analyzer().analyze(raw)
    optimized = OptimizerPipeline(optimization_budget=2).run(analyzed)

    assert optimized["num_qubits"] == 3
    assert optimized["entanglement_ratio"] > 0
    assert optimized["critical_path_length"] >= 3
    assert optimized["gate_count"] == {"h": 1, "cx": 2}


def test_gate_cancellation_does_not_create_shared_mutations():
    qernel = {
        "num_qubits": 1,
        "gates": [
            {"gate_id": 0, "gate_type": "H", "target_qubits": [0], "control_qubits": [], "params": []},
            {"gate_id": 1, "gate_type": "H", "target_qubits": [0], "control_qubits": [], "params": []},
        ],
        "dependencies": [(0, 1)],
        "gate_count": {"h": 2},
    }

    optimized = OptimizerPipeline(optimization_budget=0).run(qernel)

    assert optimized["gates"] == []
