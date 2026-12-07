"""Scheduler, HRRN, Estimator, MultiProgrammer, and gRPC integration tests."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import grpc
from grpc import aio
import pytest
import qos_mp_core

from qos_engine.main import QosServiceServicer
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc
from qos_engine.runtime.estimator import Estimator
from qos_engine.runtime.scheduler import FormulaPolicy, HRRNPolicy, ScheduledJob, Scheduler
from qos_engine.scheduler import HRRNScheduler, Job


QASM_BELL = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
QASM_DEEP = (
    'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; '
    + "h q[0]; cx q[0],q[1]; cx q[1],q[2]; " * 6
)


def test_hrrn_100_concurrent_jobs_and_priority():
    async def _run():
        sched = HRRNScheduler()
        await asyncio.gather(*(sched.submit(f"job-{i}", QASM_BELL) for i in range(100)))
        assert len(sched.queue) == 100

        # Ensure long-waiting large job overtakes freshly arrived small job
        now = time.time()
        old_large = Job(id="old", qasm_str=QASM_DEEP, arrival_time=now - 20.0, service_time=2.0)
        new_small = Job(id="new", qasm_str=QASM_BELL, arrival_time=now, service_time=1.0)
        sched.queue = [new_small, old_large]
        picked = sched.get_next(current_time=now)
        assert picked is not None and picked.id == "old"

    asyncio.run(_run())


def test_hrrn_scheduler_process_once():
    async def _run():
        sched = HRRNScheduler()
        await sched.submit("j1", QASM_BELL)
        done = await sched.process_once()
        assert done is not None
        assert done.status == "COMPLETED"
        assert len(sched.completed) == 1
        assert len(sched.queue) == 0

    asyncio.run(_run())


def test_runtime_scheduler_policies_and_dispatch():
    @dataclass
    class _Cal:
        backend_name: str = "sim_qpu"
        basis_gates: List[str] = None

        def readout_error(self, q: int) -> float:
            return 0.01

        def gate_error(self, gate: str, qubits: List[int]) -> float:
            return 0.02 if len(qubits) > 1 else 0.002

        def t2(self, q: int) -> float:
            return 100_000.0

        def gate_duration(self, gate: str, qubits: List[int]) -> float:
            return 300.0 if len(qubits) > 1 else 50.0

    class _MockRuntimeBackend:
        name = "sim_qpu"
        num_qubits = 5
        calibration = _Cal()

        def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
            return {"counts": {"00": 512, "11": 512}, "num_qubits": qernel_data.get("num_qubits", 2)}

    est = Estimator()
    f_policy = FormulaPolicy(c=0.5, beta=0.5)
    now = 100.0
    j_low = ScheduledJob("a", {}, arrival_time=99.0, estimated_fidelity=0.70, estimated_execution_time_ns=500.0, utilization=0.2)
    j_high = ScheduledJob("b", {}, arrival_time=99.0, estimated_fidelity=0.98, estimated_execution_time_ns=500.0, utilization=0.8)
    assert f_policy.select_next([j_low, j_high], now).id == "b"
    assert HRRNPolicy().select_next([j_low, j_high], now) is not None

    async def _run_loop():
        sched = Scheduler(HRRNPolicy(), [_MockRuntimeBackend()], est, poll_interval_s=0.01)
        job = await sched.submit("r1", {"num_qubits": 2, "gate_count": {"h": 1, "cx": 1}})
        assert job.assigned_backend == "sim_qpu"
        assert 0.0 < job.estimated_fidelity <= 1.0

        task = asyncio.create_task(sched.run())
        await asyncio.sleep(0.06)
        sched.stop()
        await task
        assert len(sched.completed) == 1
        assert sched.completed[0].status == "COMPLETED"

    asyncio.run(_run_loop())


def test_multiprogrammer_bundler():
    hw = qos_mp_core.HardwareTopology()
    hw.num_qubits = 5
    hw.coupling_map = [(0, 1), (1, 2), (2, 3), (3, 4)]
    hw.readout_errors = [0.01] * 5
    hw.gate_errors = [0.02] * 5
    hw.t2_times_us = [100.0] * 5
    hw.backend_name = "linear_5"

    q1 = qos_mp_core.QernelDescriptor()
    q1.id, q1.num_qubits, q1.depth, q1.entanglement_ratio, q1.parallelism = "q1", 2, 3.0, 0.5, 0.8
    q2 = qos_mp_core.QernelDescriptor()
    q2.id, q2.num_qubits, q2.depth, q2.entanglement_ratio, q2.parallelism = "q2", 2, 3.0, 0.5, 0.8

    mp = qos_mp_core.MultiProgrammer(hw, compat_threshold=0.5)
    assert mp.can_fit([q1, q2], hw) is True
    bundles = mp.bundle([q1, q2])
    assert any(len(b) == 2 for b in bundles)


def test_grpc_submit_and_queue_status():
    async def _run_grpc():
        server = aio.server()
        servicer = QosServiceServicer()
        qos_engine_pb2_grpc.add_QosServiceServicer_to_server(servicer, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()

        async with aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = qos_engine_pb2_grpc.QosServiceStub(channel)
            res = await stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string=QASM_BELL))
            assert res.status == "QUEUED"
            assert len(res.job_id) == 8

            status = await stub.GetQueueStatus(qos_engine_pb2.GetQueueStatusRequest())
            assert len(status.pending_jobs) == 1
            assert status.pending_jobs[0].job_id == res.job_id

            with pytest.raises(aio.AioRpcError) as exc_info:
                await stub.SubmitCircuit(qos_engine_pb2.SubmitCircuitRequest(qasm_string="BAD QASM"))
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        await server.stop(0)

    asyncio.run(_run_grpc())
