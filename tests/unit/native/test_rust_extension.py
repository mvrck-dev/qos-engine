"""Unit tests for the Rust PyO3 extension ``qos_compiler_core``."""

from __future__ import annotations

import pytest
import qos_compiler_core


def test_rust_native_inverse_cancellation():
    circuit = qos_compiler_core.NativeCircuit(2)
    circuit.add_gate("h", [0])
    circuit.add_gate("h", [0])
    circuit.add_gate("cx", [0, 1])

    removed = circuit.cancel_adjacent_inverse_pairs()

    assert removed == 2
    assert circuit.gate_count() == 1


def test_rust_wire_commuting_cancel_and_rz_merge():
    circuit = qos_compiler_core.NativeCircuit(2)
    circuit.add_gate("h", [0])
    circuit.add_gate("s", [1])       # disjoint wire: H on q0 commutes past S on q1
    circuit.add_gate("h", [0])
    circuit.add_gate("rz", [0], [0.2])
    circuit.add_gate("x", [1])
    circuit.add_gate("rz", [0], [0.3])

    assert circuit.cancel_adjacent_inverse_pairs() == 2
    assert circuit.merge_rz() == 1
    rz_gates = [g for g in circuit.gates() if g.name == "rz"]
    assert len(rz_gates) == 1
    assert pytest.approx(rz_gates[0].params[0]) == 0.5

    # Entangling gate on q0 blocks commutation across it
    blocked = qos_compiler_core.NativeCircuit(2)
    blocked.add_gate("h", [0])
    blocked.add_gate("cx", [0, 1])
    blocked.add_gate("h", [0])
    assert blocked.cancel_adjacent_inverse_pairs() == 0


def test_rust_native_linear_and_lookahead_routing():
    circuit = qos_compiler_core.NativeCircuit(3)
    circuit.add_gate("cx", [0, 2])

    swaps = circuit.route_linear([(0, 1), (1, 2)])
    assert swaps >= 1
    assert circuit.gate_count() >= 2

    la = qos_compiler_core.NativeCircuit(4)
    la.add_gate("cx", [0, 3])
    la.add_gate("cx", [3, 1])
    la_swaps = la.route_lookahead([(0, 1), (1, 2), (2, 3)], lookahead_depth=5)
    assert la_swaps >= 1

    disjoint = qos_compiler_core.NativeCircuit(3)
    disjoint.add_gate("cx", [0, 2])
    with pytest.raises(RuntimeError, match="no connected route"):
        disjoint.route_lookahead([(0, 1)], lookahead_depth=3)
