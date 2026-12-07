def test_qir_native_extension():
    import qos_ir_core

    qernel = qos_ir_core.Qernel()
    qernel.qir.add_gate_node(0, qos_ir_core.GateType.H, [0])
    qernel.qir.add_gate_node(1, qos_ir_core.GateType.CX, [1], [0])
    qernel.qir.add_dependency_edge(0, 1)
    qernel.compute_static_properties()

    assert qernel.static_properties.depth == 2
    assert qernel.static_properties.non_local_gate_count == 1
    assert qernel.static_properties.entanglement_ratio == 0.5


def test_multiprogrammer_native_extension():
    import qos_mp_core

    topology = qos_mp_core.HardwareTopology()
    topology.num_qubits = 5
    topology.coupling_map = [(0, 1), (1, 2), (2, 3), (3, 4)]
    topology.readout_errors = [0.01] * 5
    topology.gate_errors = [0.02] * 5
    topology.t2_times_us = [100.0] * 5
    topology.backend_name = "test_backend"

    assert topology.num_qubits == 5


def test_native_qir_python_adapter():
    from qos_engine.ir.native import to_native_qernel

    native = to_native_qernel(
        {
            "num_qubits": 2,
            "gates": [
                {"gate_id": 0, "gate_type": "H", "target_qubits": [0], "control_qubits": [], "params": []},
                {"gate_id": 1, "gate_type": "CX", "target_qubits": [1], "control_qubits": [0], "params": []},
            ],
            "dependencies": [(0, 1)],
        }
    )

    assert native is not None
    assert native.static_properties.depth == 2
    assert native.static_properties.entanglement_ratio == 0.5
