def test_rust_native_inverse_cancellation():
    import qos_compiler_core

    circuit = qos_compiler_core.NativeCircuit(2)
    circuit.add_gate("h", [0])
    circuit.add_gate("h", [0])
    circuit.add_gate("cx", [0, 1])

    removed = circuit.cancel_adjacent_inverse_pairs()

    assert removed == 2
    assert circuit.gate_count() == 1


def test_rust_native_linear_routing():
    import qos_compiler_core

    circuit = qos_compiler_core.NativeCircuit(3)
    circuit.add_gate("cx", [0, 2])

    swaps = circuit.route_linear([(0, 1), (1, 2)])

    assert swaps >= 1
    assert circuit.gate_count() >= 2
