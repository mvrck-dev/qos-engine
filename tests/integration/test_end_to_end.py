"""End-to-end integration tests for QOSEngine, CLI, Knitter, Verification, and HAL."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import Any, Dict

import pytest
from grpc import aio
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

from qos_engine import (
    CompilationResult,
    IBMRuntimeBackend,
    IonQBackend,
    QOSEngine,
    SemanticVerificationError,
    verify_small_circuits_equivalent,
)
from qos_engine.cli import main as cli_main
from qos_engine.main import QosServiceServicer
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc
from qos_engine.runtime.estimator import Estimator
from qos_engine.runtime.knitter import Knitter, KnitTask
from qos_engine.runtime.scheduler import FormulaPolicy, HRRNPolicy, Scheduler
from qos_engine.verification import verify_gate_sequence
from qos_engine.virtualizer.hal import CalibrationData, CouplingMap, PhysicalCircuit, QuantumBackend


class _ExplicitTestBackend(QuantumBackend):
    def get_coupling_map(self) -> CouplingMap:
        return CouplingMap.from_edges([(0, 1), (1, 0), (1, 2), (2, 1)], num_qubits=3)

    def get_calibration_data(self) -> CalibrationData:
        return CalibrationData(
            readout_errors=[0.01, 0.01, 0.01],
            gate_errors=[0.02, 0.02, 0.02],
            t1_times_us=[100.0, 100.0, 100.0],
            t2_times_us=[80.0, 80.0, 80.0],
            gate_durations_ns={"h": 50.0, "cx": 300.0, "measure": 1000.0},
            last_calibrated="2026-12-07T00:00:00Z",
        )

    def get_num_qubits(self) -> int:
        return 3

    def get_backend_name(self) -> str:
        return "explicit_test_qpu"

    def get_connectivity_type(self) -> str:
        return "linear"

    def transpile(self, logical_circuit: Any, optimization_level: int = 2) -> PhysicalCircuit:
        return PhysicalCircuit(
            num_physical_qubits=3,
            instructions=[
                {"gate": "h", "qubits": [0], "params": []},
                {"gate": "cx", "qubits": [0, 1], "params": []},
            ],
            logical_to_physical={0: 0, 1: 1, 2: 2},
            backend_name=self.get_backend_name(),
            depth=2,
            swap_count=0,
        )

    def execute(self, physical_circuit: PhysicalCircuit, shots: int = 1024) -> Dict[str, int]:
        return {"000": shots // 2, "011": shots - shots // 2}


def test_qos_engine_execute_end_to_end():
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
    eng = QOSEngine(_ExplicitTestBackend())
    result = eng.execute(qasm, shots=64, optimization_budget=2)

    assert isinstance(result, CompilationResult)
    assert result.metadata["backend"] == "explicit_test_qpu"
    assert result.metadata["shots"] == 64
    assert sum(result.metadata["counts"].values()) == 64
    assert 0.0 < result.fidelity_estimate.estimated_fidelity <= 1.0

    with pytest.raises(ValueError):
        eng.execute(qasm, shots=0)

    with pytest.raises(TypeError):
        eng.compile_circuit("not a circuit")  # type: ignore[arg-type]


def test_ibm_runtime_backend_introspection():
    gb = GenericBackendV2(num_qubits=4, coupling_map=[[0, 1], [1, 2], [2, 3]], seed=1)
    adapter = IBMRuntimeBackend.from_backend(gb)
    cmap = adapter.get_coupling_map()
    assert cmap.num_qubits() == 4
    assert adapter.get_connectivity_type() in {"custom", "all-to-all", "linear"}
    cal = adapter.get_calibration_data()
    assert len(cal.readout_errors) == 4


def test_ibm_runtime_backend_execute_and_props(monkeypatch):
    import qos_engine.virtualizer.backends.ibm_runtime_backend as ibm_mod

    class _FakeProps:
        last_update_date = SimpleNamespace(isoformat=lambda: "2026-12-07T00:00:00Z")

        @staticmethod
        def readout_error(q: int) -> float:
            return 0.015

        @staticmethod
        def t1(q: int) -> float:
            return 1.2e-4

        @staticmethod
        def t2(q: int) -> float:
            return 9.0e-5

    class _FakeBackend:
        name = "ibm_mock_props"
        num_qubits = 2
        coupling_map = None
        target = SimpleNamespace(
            operation_names=["h", "cx", "measure"],
            instructions=[
                SimpleNamespace(operation_name="cx", qargs=[(0, 1), (1, 0)]),
            ],
            operation_from_name=lambda n: SimpleNamespace(duration=3.0e-7 if n == "cx" else 5.0e-8),
        )

        @staticmethod
        def properties():
            return _FakeProps()

    class _FakeSampler:
        def __init__(self, mode=None):
            self.mode = mode

        def run(self, circuits, shots=1024):
            meas = SimpleNamespace(get_counts=lambda: {"00": shots // 2, "11": shots - shots // 2})
            pub = SimpleNamespace(data=SimpleNamespace(meas=meas))
            return SimpleNamespace(result=lambda: [pub])

    monkeypatch.setattr(ibm_mod, "SamplerV2", _FakeSampler)
    adapter = IBMRuntimeBackend.from_service(
        SimpleNamespace(backend=lambda name, instance=None: _FakeBackend()),
        "ibm_mock_props",
    )
    assert adapter.get_connectivity_type() == "all-to-all"
    cal = adapter.get_calibration_data()
    assert cal.readout_errors == [0.015, 0.015]
    assert pytest.approx(cal.t1_times_us[0]) == 120.0
    assert cal.last_calibrated == "2026-12-07T00:00:00Z"

    with pytest.raises(TypeError):
        adapter.transpile("not_a_circuit")
    with pytest.raises(ValueError):
        adapter.transpile(QuantumCircuit(1), optimization_level=9)
    with pytest.raises(ValueError):
        adapter.execute(
            PhysicalCircuit(2, [], {0: 0, 1: 1}, "ibm_mock_props", 0, 0),
            shots=0,
        )

    phys = PhysicalCircuit(
        num_physical_qubits=2,
        instructions=[
            {"gate": "h", "qubits": [0], "params": []},
            {"gate": "rx", "qubits": [0], "params": [0.5]},
            {"gate": "rz", "qubits": [1], "params": [0.25]},
            {"gate": "cx", "qubits": [0, 1], "params": []},
            {"gate": "barrier", "qubits": [0, 1], "params": []},
            {"gate": "reset", "qubits": [1], "params": []},
            {"gate": "measure", "qubits": [0, 1], "params": []},
        ],
        logical_to_physical={0: 0, 1: 1},
        backend_name="ibm_mock_props",
        depth=4,
        swap_count=0,
    )
    counts = adapter.execute(phys, shots=100)
    assert counts == {"00": 50, "11": 50}


def test_pennylane_adapter_with_stub_tape():
    from qos_engine.frontend.adapters.pennylane_adapter import PennyLaneAdapter

    adapter = PennyLaneAdapter()
    assert adapter._map_gate_type("Hadamard") == "H"
    assert adapter._map_gate_type("UnknownGate") == "UNKNOWN"
    assert adapter._split_control_target("CNOT", [0, 1]) == ([0], [1])
    assert adapter._split_control_target("Toffoli", [0, 1, 2]) == ([0, 1], [2])

    def _make_op(cls_name: str, wires: list[int], params: list[float]):
        cls = type(cls_name, (), {})
        obj = cls()
        obj.wires = wires
        obj.parameters = params
        return obj

    class _FakeTape:
        wires = [0, 1]
        operations = [
            _make_op("Hadamard", [0], []),
            _make_op("CNOT", [0, 1], []),
            _make_op("RZ", [1], [0.5]),
        ]
        measurements = [_make_op("Measure", [0], [])]

    # Simulate available PennyLane without requiring package installation
    adapter._available = True
    adapter._qml = SimpleNamespace(tape=SimpleNamespace(QuantumTape=_FakeTape))
    qernel = adapter.convert_tape(_FakeTape())
    assert qernel["num_qubits"] == 2
    assert qernel["num_clbits"] == 1
    assert [g["gate_type"] for g in qernel["gates"]] == ["H", "CX", "RZ", "MEASURE"]


def test_verification_edge_cases_and_structural_checks():
    qc_cl = QuantumCircuit(1, 1)
    with pytest.raises(SemanticVerificationError):
        verify_small_circuits_equivalent(qc_cl, QuantumCircuit(1))

    with pytest.raises(SemanticVerificationError):
        verify_small_circuits_equivalent(QuantumCircuit(1), QuantumCircuit(2))

    res = verify_gate_sequence(
        [{"gate_type": "H"}, {"gate_type": "CX"}],
        [{"gate_type": "CX"}, {"gate_type": "H"}],
    )
    assert res["equivalent"] is True

    with pytest.raises(SemanticVerificationError):
        verify_gate_sequence([{"gate_type": "CUSTOM"}], [{"gate_type": "CUSTOM"}])

    with pytest.raises(SemanticVerificationError):
        verify_gate_sequence([{"gate_type": "H"}], [{"gate_type": "X"}])


def test_knitter_context_manager_and_errors():
    with Knitter(num_workers=2) as knitter:
        dist = knitter.knit(
            [
                KnitTask("sub1", {"0": 75, "1": 25}, num_qubits=1, cut_index=0),
                KnitTask("sub2", {"0": 50, "1": 50}, num_qubits=1, cut_index=1),
            ],
            original_num_qubits=2,
        )
        assert abs(sum(dist.values()) - 1.0) < 1e-9
        assert knitter.unbundle({"00": 10}, qernel_sizes=[]) == []
        with pytest.raises(ValueError):
            knitter.unbundle({"00": 10}, qernel_sizes=[3])
        assert knitter.knit([], original_num_qubits=2) == {}


def test_runtime_scheduler_dag_and_failure():
    class _FailingBackend:
        name = "failing"
        num_qubits = 2
        calibration = SimpleNamespace(
            backend_name="failing",
            basis_gates=["h", "cx"],
            readout_error=lambda q: 0.01,
            gate_error=lambda g, qs: 0.01,
            t2=lambda q: 50_000.0,
            gate_duration=lambda g, qs: 100.0,
        )

        def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
            raise RuntimeError("hardware offline")

    async def _run():
        sched = Scheduler(FormulaPolicy(), [_FailingBackend()], Estimator(), poll_interval_s=0.01)
        dag_qernel = {
            "num_qubits": 2,
            "qir_dag": {
                "0": {"gate": "h", "children": ["1"]},
                "1": {"gate": "cx", "children": []},
            },
        }
        job = await sched.submit("fail-1", dag_qernel)
        assert job.estimated_execution_time_ns == 350.0
        t = asyncio.create_task(sched.run())
        await asyncio.sleep(0.05)
        sched.stop()
        await t
        assert sched.completed[0].status == "FAILED"

    asyncio.run(_run())


def test_cli_submit_and_queue_against_grpc_server(tmp_path, monkeypatch, capsys):
    qasm_file = tmp_path / "circ.qasm"
    qasm_file.write_text('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];', encoding="utf-8")

    # Run gRPC aio server on a dedicated background thread event loop so synchronous qos-cli channel can talk to it
    import threading

    loop = asyncio.new_event_loop()
    port_holder: list[int] = []
    ready = threading.Event()
    stop_evt = threading.Event()

    async def _serve():
        server = aio.server()
        qos_engine_pb2_grpc.add_QosServiceServicer_to_server(QosServiceServicer(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        port_holder.append(port)
        await server.start()
        ready.set()
        while not stop_evt.is_set():
            await asyncio.sleep(0.02)
        await server.stop(0)

    thread = threading.Thread(target=lambda: loop.run_until_complete(_serve()), daemon=True)
    thread.start()
    assert ready.wait(timeout=5)
    addr = f"127.0.0.1:{port_holder[0]}"

    try:
        monkeypatch.setattr(sys, "argv", ["qos-cli", "submit", "--circuit", str(qasm_file), "--host", addr])
        cli_main()
        out_submit = capsys.readouterr().out
        assert "Status: QUEUED" in out_submit

        monkeypatch.setattr(sys, "argv", ["qos-cli", "queue", "--host", addr])
        cli_main()
        out_queue = capsys.readouterr().out
        assert "Pending Jobs:" in out_queue
        assert "QUEUED" in out_queue

        monkeypatch.setattr(sys, "argv", ["qos-cli", "submit", "--host", addr])
        with pytest.raises(SystemExit):
            cli_main()

        monkeypatch.setattr(sys, "argv", ["qos-cli", "queue", "--host", addr, "--json"])
        cli_main()
        out_queue_json = capsys.readouterr().out
        assert '"pending_jobs"' in out_queue_json

        monkeypatch.setattr(sys, "argv", ["qos-cli", "top", "--host", addr, "--once"])
        cli_main()
        out_top = capsys.readouterr().out
        assert "QOS Live Monitor" in out_top

        monkeypatch.setattr(sys, "argv", ["qos-cli", "compile", "--circuit", str(qasm_file), "--partition", "--json"])
        cli_main()
        out_compile_json = capsys.readouterr().out
        assert '"num_qubits": 2' in out_compile_json
        assert '"partitions"' in out_compile_json

        monkeypatch.setattr(sys, "argv", ["qos-cli", "compile", "--circuit", str(qasm_file)])
        cli_main()
        out_compile_rich = capsys.readouterr().out
        assert "Qernel Compilation Profile" in out_compile_rich

        monkeypatch.setattr(sys, "argv", ["qos-cli", "doctor", "--ping", addr, "--json"])
        cli_main()
        out_doctor = capsys.readouterr().out
        assert '"ONLINE"' in out_doctor

        monkeypatch.setattr(sys, "argv", ["qos-cli", "docs"])
        cli_main()
        assert "QOS Engine Built-in Reference Topics" in capsys.readouterr().out

        monkeypatch.setattr(sys, "argv", ["qos-cli", "docs", "--all"])
        cli_main()
        assert "Runtime Kernel & Mathematical Models" in capsys.readouterr().out

        monkeypatch.setattr(sys, "argv", ["qos-cli", "live", "--jobs", "3"])
        cli_main()
        assert "Live gRPC Batch Complete:" in capsys.readouterr().out

        monkeypatch.setattr(sys, "argv", ["qos-cli", "benchmark", "--jobs", "20"])
        cli_main()
        out_bench = capsys.readouterr().out
        assert "Scheduler Benchmark" in out_bench
    finally:
        stop_evt.set()
        thread.join(timeout=5)
        loop.close()


def test_grpc_servicer_background_worker_processes_queue(tmp_path):
    async def _run():
        servicer = QosServiceServicer()
        server = aio.server()
        qos_engine_pb2_grpc.add_QosServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        worker = asyncio.create_task(servicer.scheduler.run(poll_interval_s=0.01))

        try:
            async with aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = qos_engine_pb2_grpc.QosServiceStub(channel)
                qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
                sub = await stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string=qasm))
                assert sub.status == "QUEUED"
                await asyncio.sleep(0.08)
                status = await stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
                assert len(status.completed_jobs) == 1
                assert status.completed_jobs[0].status == "COMPLETED"
        finally:
            servicer.scheduler.stop()
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
            await server.stop(0)

    asyncio.run(_run())


def test_ionq_backend_and_multi_vendor_execution():
    with pytest.raises(RuntimeError, match="explicit executor callable or IONQ_API_KEY"):
        IonQBackend()

    ionq = IonQBackend(
        "ionq_aria_test",
        num_qubits=6,
        executor=lambda phys, shots: {"00": shots // 2, "11": shots - shots // 2},
    )
    assert ionq.get_connectivity_type() == "all-to-all"
    assert len(ionq.get_calibration_data().readout_errors) == 6

    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
    res = QOSEngine(ionq).execute(qasm, shots=100)
    assert res.physical_circuit.swap_count == 0
    assert res.metadata["backend"] == "ionq_aria_test"
    assert res.metadata["counts"] == {"00": 50, "11": 50}


def test_cirq_adapter_with_stub_circuit():
    from qos_engine.frontend.adapters.cirq_adapter import CirqAdapter

    adapter = CirqAdapter()
    if not adapter.is_available():
        with pytest.raises(RuntimeError):
            adapter.convert(None)

    def _op(gate_cls_name: str, qubits: list[str], rads: float | None = None):
        gate_cls = type(gate_cls_name, (), {})
        gate_obj = gate_cls()
        if rads is not None:
            gate_obj.rads = rads
        return SimpleNamespace(gate=gate_obj, qubits=qubits)

    fake_circuit = SimpleNamespace(
        all_qubits=lambda: ["q0", "q1"],
        all_operations=lambda: [
            _op("H", ["q0"]),
            _op("CNOT", ["q0", "q1"]),
            _op("Rx", ["q1"], rads=0.4),
            _op("MeasurementGate", ["q0"]),
        ],
    )
    adapter._available = True
    adapter._cirq = SimpleNamespace()
    qernel = adapter.convert(fake_circuit)
    assert qernel["num_qubits"] == 2
    assert qernel["num_clbits"] == 1
    assert [g["gate_type"] for g in qernel["gates"]] == ["H", "CX", "RX", "MEASURE"]


def test_partition_cut_qernel_and_scheduler_bundling():
    import qos_mp_core
    from qos_engine.scheduler import HRRNScheduler

    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; h q[0]; cx q[0],q[1]; cx q[1],q[2]; h q[2];'
    parts = QOSEngine().compile_and_partition(qasm, optimization_budget=2)
    assert len(parts) >= 2

    async def _bundle():
        sched = HRRNScheduler()
        await sched.submit("j1", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')
        await sched.submit("j2", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')
        hw = qos_mp_core.HardwareTopology()
        hw.num_qubits = 5
        hw.coupling_map = [(0, 1), (1, 2), (2, 3), (3, 4)]
        hw.readout_errors, hw.gate_errors, hw.t2_times_us = [0.01] * 5, [0.02] * 5, [100.0] * 5
        hw.backend_name = "linear_5"
        bundles = sched.bundle_jobs(hw, compat_threshold=0.5)
        assert any(len(b) == 2 for b in bundles)

    asyncio.run(_bundle())


def test_cli_scenarios_qir_agnostic_and_scaffold(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["qos-cli", "scenarios"])
    cli_main()
    assert "QOS Engine Preprogrammed Interactive Scenarios" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["qos-cli", "run-scenario", "--all"])
    cli_main()
    out_sc = capsys.readouterr().out
    assert "Result [bell-qasm3]: PASS" in out_sc
    assert "Result [grpc-roundtrip]: PASS" in out_sc

    monkeypatch.setattr(sys, "argv", ["qos-cli", "test-qir"])
    cli_main()
    assert "QIR Cross-Layer Inspection" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["qos-cli", "test-agnostic"])
    cli_main()
    assert "Hardware-Agnostic Cross-Topology Evaluation" in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "argv",
        ["qos-cli", "scaffold", "vendor", "rigetti_test", "--topology", "grid", "--qubits", "8", "--out-dir", str(tmp_path)],
    )
    cli_main()
    assert (tmp_path / "qos_engine" / "virtualizer" / "backends" / "rigetti_test_backend.py").is_file()
    assert (tmp_path / "tests" / "unit" / "test_rigetti_test_backend.py").is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        ["qos-cli", "scaffold", "adapter", "quil_test", "--source-type", "Program", "--out-dir", str(tmp_path)],
    )
    cli_main()
    assert (tmp_path / "qos_engine" / "frontend" / "adapters" / "quil_test_adapter.py").is_file()
    assert (tmp_path / "tests" / "unit" / "frontend" / "test_quil_test_adapter.py").is_file()
