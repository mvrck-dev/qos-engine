"""Topology, HAL, BackendRegistry, and native routing tests."""

from __future__ import annotations

import pytest
import qos_compiler_core
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

from qos_engine.topology import TopologyRouter
from qos_engine.virtualizer.backends.ibm_runtime_backend import IBMRuntimeBackend
from qos_engine.virtualizer.backends.registry import BackendRegistry
from qos_engine.virtualizer.hal import CouplingMap


def test_coupling_map_queries():
    cmap = CouplingMap.from_edges([(0, 1), (1, 0), (1, 2), (2, 1)], num_qubits=3)
    assert cmap.num_qubits() == 3
    assert cmap.get_neighbors(1) == [0, 2]
    assert cmap.is_connected(0, 1) is True
    assert cmap.is_connected(0, 2) is False

    with pytest.raises(ValueError):
        cmap.get_neighbors(9)

    full = CouplingMap.fully_connected(4)
    assert len(full.get_edges()) == 12


def test_topology_router_requires_explicit_backend():
    with pytest.raises(ValueError, match="explicit backend"):
        TopologyRouter()

    class NoTarget:
        pass

    with pytest.raises(ValueError, match="target"):
        TopologyRouter(NoTarget()).route(QuantumCircuit(1))


def test_topology_router_routes_against_explicit_target():
    backend = GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=42)
    router = TopologyRouter(backend)

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    routed = router.route(qc, optimization_level=2)
    assert routed.num_qubits == 5

    adapter = IBMRuntimeBackend.from_backend(backend)
    phys = adapter.transpile(qc, optimization_level=1)
    assert phys.num_physical_qubits == 5
    assert phys.depth >= 1


def test_backend_registry_crud():
    backend = GenericBackendV2(num_qubits=3, seed=7)
    adapter = IBMRuntimeBackend.from_backend(backend)
    reg = BackendRegistry()
    reg.register(adapter)
    name = adapter.get_backend_name()
    assert reg.get(name.upper()) is adapter
    assert name.lower() in reg.names()
    reg.remove(name)
    assert reg.get(name) is None


def test_rust_route_linear_disconnected_and_1q_remap():
    # Disconnected graph (0-1) and isolated (2) must fail loudly
    disconnected = qos_compiler_core.NativeCircuit(3)
    disconnected.add_gate("cx", [0, 2])
    with pytest.raises(RuntimeError, match="no connected route"):
        disconnected.route_linear([(0, 1)])

    # Connected linear chain 0-1-2: cx(0, 2) inserts swap(0, 1) and remaps 1q gate on q0 -> p1
    routed = qos_compiler_core.NativeCircuit(3)
    routed.add_gate("cx", [0, 2])
    routed.add_gate("h", [0])
    swaps = routed.route_linear([(0, 1), (1, 2)])
    assert swaps == 1
    gates = routed.gates()
    assert gates[0].name == "swap"
    assert gates[-1].name == "h"
    assert gates[-1].qubits == [1]
