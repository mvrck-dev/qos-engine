"""Unit and integration tests for advanced optimizer passes, Quil/Braket HAL, mitigation, profiler, VQE, gRPC, and CLI."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

from qos_engine import (
    BraketBackend,
    QOSEngine,
    QubitTimelineProfiler,
    ReadoutMitigator,
    VariationalBatchRunner,
    ZeroNoiseExtrapolator,
)
from qos_engine.cli import main as cli_main
from qos_engine.frontend.adapters.quil_adapter import QuilAdapter
from qos_engine.main import QosServiceServicer
from qos_engine.optimizer.advanced_passes import (
    CommutativeCXCancellationPass,
    DeadQubitEliminationPass,
    OneQubitFusionPass,
)
from qos_engine.proto import qos_engine_pb2
from qos_engine.scheduler import HRRNScheduler
from qos_engine.verification import verify_small_circuits_equivalent
from qos_engine.virtualizer.backends.ionq_backend import IonQBackend
from qos_engine.virtualizer.hal import CalibrationData, PhysicalCircuit


def _qernel_to_qc(qernel: dict) -> QuantumCircuit:
    qc = QuantumCircuit(qernel["num_qubits"])
    for g in qernel["gates"]:
        gt = g["gate_type"].upper()
        ctrls = g.get("control_qubits", [])
        tgts = g.get("target_qubits", [])
        qs = ctrls + tgts
        ps = g.get("params", [])
        if gt == "H":
            qc.h(tgts[0])
        elif gt == "X":
            qc.x(tgts[0])
        elif gt == "Y":
            qc.y(tgts[0])
        elif gt == "Z":
            qc.z(tgts[0])
        elif gt == "S":
            qc.s(tgts[0])
        elif gt in {"SDG", "S_DG"}:
            qc.sdg(tgts[0])
        elif gt == "T":
            qc.t(tgts[0])
        elif gt in {"TDG", "T_DG"}:
            qc.tdg(tgts[0])
        elif gt == "RX":
            qc.rx(ps[0], tgts[0])
        elif gt == "RY":
            qc.ry(ps[0], tgts[0])
        elif gt == "RZ":
            qc.rz(ps[0], tgts[0])
        elif gt == "CX":
            qc.cx(qs[0], qs[1])
    return qc


def test_one_qubit_fusion_preserves_unitary() -> None:
    qernel = {
        "num_qubits": 2,
        "gates": [
            {"gate_id": 0, "gate_type": "H", "control_qubits": [], "target_qubits": [0], "params": []},
            {"gate_id": 1, "gate_type": "S", "control_qubits": [], "target_qubits": [0], "params": []},
            {"gate_id": 2, "gate_type": "T", "control_qubits": [], "target_qubits": [0], "params": []},
            {"gate_id": 3, "gate_type": "RX", "control_qubits": [], "target_qubits": [0], "params": [0.7]},
            {"gate_id": 4, "gate_type": "RY", "control_qubits": [], "target_qubits": [0], "params": [-0.3]},
            {"gate_id": 5, "gate_type": "RZ", "control_qubits": [], "target_qubits": [0], "params": [1.1]},
            {"gate_id": 6, "gate_type": "CX", "control_qubits": [0], "target_qubits": [1], "params": []},
            {"gate_id": 7, "gate_type": "H", "control_qubits": [], "target_qubits": [0], "params": []},
            {"gate_id": 8, "gate_type": "H", "control_qubits": [], "target_qubits": [0], "params": []},
        ],
        "dependencies": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)],
    }
    orig_qc = _qernel_to_qc(qernel)
    fused = OneQubitFusionPass().run(qernel)
    assert len(fused["gates"]) <= 4
    fused_qc = _qernel_to_qc(fused)
    assert Operator(orig_qc).equiv(Operator(fused_qc))


def test_commutative_cx_cancellation_and_dead_qubit_compaction() -> None:
    qernel = {
        "num_qubits": 5,
        "gates": [
            {"gate_id": 0, "gate_type": "H", "control_qubits": [], "target_qubits": [1], "params": []},
            {"gate_id": 1, "gate_type": "CX", "control_qubits": [1], "target_qubits": [3], "params": []},
            {"gate_id": 2, "gate_type": "Z", "control_qubits": [], "target_qubits": [1], "params": []},
            {"gate_id": 3, "gate_type": "X", "control_qubits": [], "target_qubits": [3], "params": []},
            {"gate_id": 4, "gate_type": "CX", "control_qubits": [1], "target_qubits": [3], "params": []},
        ],
        "dependencies": [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)],
    }
    reduced = CommutativeCXCancellationPass().run(qernel)
    types = [g["gate_type"] for g in reduced["gates"]]
    assert "CX" not in types
    assert types == ["H", "Z", "X"]
    assert verify_small_circuits_equivalent(_qernel_to_qc(qernel), _qernel_to_qc(reduced))["equivalent"] is True

    compacted = DeadQubitEliminationPass().run(reduced)
    assert compacted["num_qubits"] == 2
    assert compacted["qubit_compaction_map"] == {1: 0, 3: 1}


def test_engine_compile_with_deep_optimize() -> None:
    qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
s q[0];
t q[0];
cx q[0], q[2];
z q[0];
cx q[0], q[2];
"""
    res = QOSEngine().compile(qasm, optimization_budget=2, deep_optimize=True)
    gate_types = [g["gate_type"] for g in res["gates"]]
    assert "CX" not in gate_types
    assert len(res["gates"]) <= 3


def test_quil_adapter_parses_and_validates() -> None:
    quil = """
# Bell + rotation sample
PRAGMA INITIAL_REWIRING "GREEDY"
DECLARE ro BIT[2]
H 0
RX(pi/2) 1
CNOT 0 1
RZ(0.25) 1
MEASURE 0 ro[0]
RESET 1
"""
    qernel = QuilAdapter().convert(quil)
    assert qernel["num_qubits"] == 2
    assert qernel["num_clbits"] == 1
    assert [g["gate_type"] for g in qernel["gates"]] == ["H", "RX", "CX", "RZ", "MEASURE", "RESET"]
    assert math.isclose(qernel["gates"][1]["params"][0], math.pi / 2.0)

    with pytest.raises(ValueError):
        QuilAdapter().convert("")
    with pytest.raises(ValueError):
        QuilAdapter().convert("UNKNOWN_OP 0")
    with pytest.raises(ValueError):
        QuilAdapter().convert("H -1")


def test_braket_backend_contract_qasm3_and_execution() -> None:
    with pytest.raises(RuntimeError):
        BraketBackend(num_qubits=4)
    with pytest.raises(ValueError):
        BraketBackend(num_qubits=0, executor=lambda p, s: {})

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    backend = BraketBackend(
        backend_name="braket_ionq_harmony",
        num_qubits=6,
        connectivity="all-to-all",
        executor=lambda phys, shots: {"00": shots // 2, "11": shots - shots // 2},
    )
    assert backend.get_coupling_map().is_connected(0, 5)
    assert backend.get_connectivity_type() == "all-to-all"
    phys = backend.transpile(qc)
    qasm3 = BraketBackend.to_braket_qasm3(phys)
    assert "OPENQASM 3.0;" in qasm3
    assert "h q[0];" in qasm3
    assert "c[0] = measure q[0];" in qasm3

    counts = backend.execute(phys, shots=100)
    assert counts["00"] == 50

    linear = BraketBackend(num_qubits=4, connectivity="linear", device_arn="arn:aws:braket:::device/qpu/test")
    assert linear.get_coupling_map().is_connected(0, 1)
    assert not linear.get_coupling_map().is_connected(0, 3)


def test_readout_mitigator_and_zero_noise_extrapolator() -> None:
    cal = CalibrationData(
        readout_errors=[0.05, 0.05],
        gate_errors=[0.005, 0.005],
        t1_times_us=[100.0, 100.0],
        t2_times_us=[80.0, 80.0],
        gate_durations_ns={"rx": 50.0, "cx": 300.0},
        last_calibrated="2026-01-01T00:00:00Z",
    )
    mitigator = ReadoutMitigator()
    mat = mitigator.build_assignment_matrix([0.1, 0.1])
    assert mat.shape == (4, 4)
    assert math.isclose(float(mat[:, 0].sum()), 1.0)

    raw = {"00": 902, "01": 48, "10": 48, "11": 2}
    mitigated = mitigator.mitigate(raw, cal)
    assert math.isclose(sum(mitigated.values()), 1.0, rel_tol=1e-6)
    assert mitigated["00"] > 0.902

    with pytest.raises(ValueError):
        mitigator.build_assignment_matrix([])
    with pytest.raises(ValueError):
        mitigator.mitigate({"00": 10}, cal, physical_qubits=[0])

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    assert ZeroNoiseExtrapolator.fold_circuit(qc, 1).depth() == qc.depth()
    folded3 = ZeroNoiseExtrapolator.fold_circuit(qc, 3)
    assert folded3.depth() > qc.depth()
    with pytest.raises(ValueError):
        ZeroNoiseExtrapolator.fold_circuit(qc, 2)

    zne = ZeroNoiseExtrapolator.extrapolate([1.0, 3.0, 5.0], [0.85, 0.75, 0.65], order=1)
    assert math.isclose(zne, 0.90, rel_tol=1e-6)
    with pytest.raises(ValueError):
        ZeroNoiseExtrapolator.extrapolate([1.0], [0.9])


def test_timeline_profiler_and_variational_batch_runner() -> None:
    phys = PhysicalCircuit(
        num_physical_qubits=3,
        instructions=[
            {"gate": "h", "qubits": [0], "params": []},
            {"gate": "cx", "qubits": [0, 1], "params": []},
            {"gate": "cx", "qubits": [0, 1], "params": []},
            {"gate": "barrier", "qubits": [0, 1, 2], "params": []},
            {"gate": "x", "qubits": [2], "params": []},
        ],
        logical_to_physical={0: 0, 1: 1, 2: 2},
        backend_name="mock",
        depth=4,
        swap_count=0,
    )
    cal = CalibrationData(
        readout_errors=[0.01] * 3,
        gate_errors=[0.001] * 3,
        t1_times_us=[100.0] * 3,
        t2_times_us=[80.0] * 3,
        gate_durations_ns={"h": 50.0, "cx": 300.0, "x": 50.0},
        last_calibrated="2026-01-01T00:00:00Z",
    )
    prof = QubitTimelineProfiler(dd_threshold_ns=400.0).profile(phys, cal)
    assert prof.critical_path_ns == 700.0
    assert len(prof.idle_windows) >= 1
    assert any(h["qubit"] == 2 and h["recommended_sequence"] == "CPMG" for h in prof.dd_hints)
    prof_xy4 = QubitTimelineProfiler(dd_threshold_ns=300.0).profile(phys, cal)
    assert any(h["qubit"] == 2 and h["recommended_sequence"] == "XY4" for h in prof_xy4.dd_hints)

    theta = Parameter("theta")
    vqe = QuantumCircuit(1, 1)
    vqe.rx(theta, 0)
    vqe.measure(0, 0)

    def _mock_exec(p: PhysicalCircuit, shots: int) -> dict[str, int]:
        angle = float(p.instructions[0]["params"][0])
        p0 = math.cos(angle / 2.0) ** 2
        c0 = int(round(p0 * shots))
        return {"0": c0, "1": shots - c0}

    backend = IonQBackend(num_qubits=2, executor=_mock_exec)
    runner = VariationalBatchRunner(backend, use_readout_mitigation=True)
    sweep = runner.run_sweep(vqe, [{"theta": 0.0}, {"theta": math.pi}], shots=500)
    assert len(sweep) == 2
    assert sweep[0].expectation_z_parity > 0.9
    assert sweep[1].expectation_z_parity < -0.9


def test_scheduler_cancel_and_grpc_metrics() -> None:
    async def _run() -> None:
        sched = HRRNScheduler()
        job = await sched.submit("job-1", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0];')
        cancelled, st = await sched.cancel_job(job.id)
        assert cancelled is True and st == "CANCELLED"
        assert await sched.cancel_job(job.id) == (False, "CANCELLED")
        assert await sched.cancel_job("missing-id") == (False, "NOT_FOUND")

        metrics = await sched.get_metrics()
        assert metrics["total_submitted"] == 1
        assert metrics["cancelled_count"] == 1
        assert metrics["pending_count"] == 0

        servicer = QosServiceServicer(sched)
        ctx = SimpleNamespace()
        cancel_resp = await servicer.CancelJob(qos_engine_pb2.CancelJobRequest(job_id="nope"), ctx)
        assert cancel_resp.cancelled is False
        assert cancel_resp.status == "NOT_FOUND"

        metrics_resp = await servicer.GetEngineMetrics(qos_engine_pb2.GetEngineMetricsRequest(), ctx)
        assert metrics_resp.total_submitted == 1
        assert metrics_resp.cancelled_count == 1

    asyncio.run(_run())


def test_cli_profile_and_mitigate_commands(capsys: pytest.CaptureFixture[str]) -> None:
    qasm = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
    cli_main(["profile", "--qasm", qasm])
    out1 = capsys.readouterr().out
    assert "Hardware ASAP Timeline Profile" in out1

    cli_main(["mitigate", "--qasm", qasm])
    out2 = capsys.readouterr().out
    assert "Error Mitigation & ZNE Analysis" in out2
    assert "Richardson ZNE" in out2
