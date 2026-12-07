"""Public orchestration APIs for compilation and execution.

This module exposes :class:`QOSEngine`, the primary library entry point, and
:class:`CompilationResult`, the structured result returned by execution.
"""

import asyncio
import logging
import uuid
import grpc
from grpc import aio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from qos_engine.scheduler import HRRNScheduler
from qos_engine.proto import qos_engine_pb2, qos_engine_pb2_grpc
from qiskit import QuantumCircuit

from .frontend.adapters.openqasm_adapter import OpenQASMAdapter
from .frontend.adapters.qiskit_adapter import QiskitAdapter
from .frontend.analyzer import Analyzer
from .ir.native import to_native_qernel
from .optimizer.advanced_passes import CommutativeCXCancellationPass, OneQubitFusionPass
from .optimizer.passes import OptimizerPipeline
from .runtime.estimator import Estimator
from .runtime.knitter import partition_cut_qernel

logger = logging.getLogger(__name__)


@dataclass
class CompilationResult:
    """One completed vendor-neutral compilation lifecycle result."""

    qernel: Dict[str, Any]
    physical_circuit: Optional[Any] = None
    fidelity_estimate: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class QOSEngine:
    """Public orchestration API for the QOS compilation lifecycle.

    The engine keeps SDK-specific operations behind adapters and the HAL.  A
    compile call produces an enriched vendor-neutral Qernel; an execution call
    additionally performs backend transpilation, fidelity estimation, and
    execution through a `QuantumBackend` implementation.
    """

    def __init__(self, backend: Optional[Any] = None) -> None:
        """Initialize the engine with an optional quantum backend.

        Parameters
        ----------
        backend:
            A concrete :class:`QuantumBackend`; execution requires a backend.
        """
        self.backend = backend
        self.analyzer = Analyzer()
        self.estimator = Estimator()

    def _finalize_qernel(
        self,
        raw: Dict[str, Any],
        optimization_budget: int,
        deep_optimize: bool = False,
    ) -> Dict[str, Any]:
        analyzed = self.analyzer.analyze(raw)
        pipeline = OptimizerPipeline(optimization_budget=optimization_budget)
        if deep_optimize:
            pipeline.add_pass(CommutativeCXCancellationPass(), index=1)
            pipeline.add_pass(OneQubitFusionPass(), index=2)
        result = pipeline.run(analyzed)
        result.setdefault("id", "qernel")

        native = to_native_qernel(result)
        if native is not None:
            result["native_qir_depth"] = native.static_properties.depth
            result["native_non_local_gate_count"] = native.static_properties.non_local_gate_count
            result["native_cut_candidates"] = native.refined_qir.get_cut_candidates()
        return result

    def compile(
        self,
        qasm: str,
        optimization_budget: int = 2,
        deep_optimize: bool = False,
    ) -> Dict[str, Any]:
        """Parse, analyze, and optimize OpenQASM 2 or QASM 3 text."""
        try:
            raw = OpenQASMAdapter().convert(qasm)
        except (TypeError, ValueError):
            circuit = QuantumCircuit.from_qasm_str(qasm)
            raw = QiskitAdapter().convert(circuit)
        return self._finalize_qernel(raw, optimization_budget, deep_optimize=deep_optimize)

    def compile_circuit(
        self,
        circuit: QuantumCircuit,
        optimization_budget: int = 2,
        deep_optimize: bool = False,
    ) -> Dict[str, Any]:
        """Compile an existing Qiskit circuit through the canonical pipeline."""
        if not isinstance(circuit, QuantumCircuit):
            raise TypeError(
                f"compile_circuit expects QuantumCircuit, got {type(circuit).__name__}."
            )
        raw = QiskitAdapter().convert(circuit)
        return self._finalize_qernel(raw, optimization_budget, deep_optimize=deep_optimize)

    def compile_and_partition(
        self,
        qasm: str,
        optimization_budget: int = 2,
    ) -> List[Dict[str, Any]]:
        """Compile QASM and partition into sub-Qernels across any virtual cuts."""
        qernel = self.compile(qasm, optimization_budget=optimization_budget)
        return partition_cut_qernel(qernel)

    def execute(
        self,
        qasm: str,
        shots: int = 1024,
        optimization_budget: int = 2,
        backend: Optional[Any] = None,
    ) -> CompilationResult:
        """Compile and execute a QASM circuit on real or vendor-backed hardware."""
        if shots <= 0:
            raise ValueError("shots must be a positive integer")

        target = backend or self.backend
        if target is None:
            raise RuntimeError(
                "Execution requires an explicit real QuantumBackend; "
                "use IBMRuntimeBackend.from_service(...) or from_backend(...)"
            )

        circuit = QuantumCircuit.from_qasm_str(qasm)
        if circuit.num_clbits == 0:
            circuit.measure_all()
        qernel = self.compile_circuit(circuit, optimization_budget)

        physical = target.transpile(circuit)
        layout = physical.logical_to_physical
        calibration = target.get_calibration_data()
        estimate = self.estimator.estimate(qernel, calibration, layout)
        counts = target.execute(physical, shots=shots)

        result = CompilationResult(
            qernel=qernel,
            physical_circuit=physical,
            fidelity_estimate=estimate,
            metadata={"backend": target.get_backend_name(), "shots": shots, "counts": counts},
        )
        logger.info("Executed %d shots on %s", shots, target.get_backend_name())
        return result


class QosServiceServicer(qos_engine_pb2_grpc.QosServiceServicer):
    """Serve circuit submission and queue-status gRPC requests."""

    def __init__(self, scheduler: Optional[HRRNScheduler] = None):
        """Initialize the service and its scheduler."""
        self.scheduler = scheduler or HRRNScheduler()

    async def SubmitCircuit(self, request, context):
        """Submit a circuit for processing."""
        job_id = str(uuid.uuid4())[:8]
        try:
            job = await self.scheduler.submit(job_id, request.qasm_string)
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
            return qos_engine_pb2.SubmitCircuitResponse(job_id="", status="INVALID")
        return qos_engine_pb2.SubmitCircuitResponse(
            job_id=job.id,
            status=job.status,
        )

    async def GetQueueStatus(self, request, context):
        """Get the status of the circuit queue."""
        async with self.scheduler._lock:
            pending = [
                qos_engine_pb2.JobStatus(
                    job_id=j.id,
                    status=j.status,
                    arrival_time=j.arrival_time,
                )
                for j in self.scheduler.queue
            ]
            completed = [
                qos_engine_pb2.JobStatus(
                    job_id=j.id,
                    status=j.status,
                    arrival_time=j.arrival_time,
                )
                for j in getattr(self.scheduler, "completed", [])
            ]

        return qos_engine_pb2.GetQueueStatusResponse(
            pending_jobs=pending,
            completed_jobs=completed,
        )

    async def CancelJob(self, request, context):
        """Cancel a queued job by ID if it has not started running."""
        cancelled, status = await self.scheduler.cancel_job(request.job_id)
        return qos_engine_pb2.CancelJobResponse(
            job_id=request.job_id,
            cancelled=cancelled,
            status=status,
        )

    async def GetEngineMetrics(self, request, context):
        """Return aggregate scheduler and queue metrics."""
        m = await self.scheduler.get_metrics()
        return qos_engine_pb2.GetEngineMetricsResponse(
            pending_count=int(m["pending_count"]),
            completed_count=int(m["completed_count"]),
            failed_count=int(m["failed_count"]),
            cancelled_count=int(m["cancelled_count"]),
            total_submitted=int(m["total_submitted"]),
            avg_service_time_s=float(m["avg_service_time_s"]),
        )


async def serve(
    listen_addr: str = "[::]:50051",
    process_queue: bool = True,
    poll_interval_s: float = 0.05,
) -> None:
    """Start the QOS gRPC server, HRRN worker loop, and wait for termination."""
    servicer = QosServiceServicer()
    server = aio.server()
    qos_engine_pb2_grpc.add_QosServiceServicer_to_server(servicer, server)
    server.add_insecure_port(listen_addr)
    logging.info("Starting QOS gRPC server on %s", listen_addr)
    await server.start()

    worker_task: Optional[asyncio.Task[None]] = None
    if process_queue:
        worker_task = asyncio.create_task(servicer.scheduler.run(poll_interval_s=poll_interval_s))

    try:
        await server.wait_for_termination()
    finally:
        if worker_task is not None:
            servicer.scheduler.stop()
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass


def run_server(listen_addr: str = "[::]:50051", process_queue: bool = True) -> None:
    """Synchronous entry point for the ``qos-server`` script and CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(serve(listen_addr=listen_addr, process_queue=process_queue))
    except KeyboardInterrupt:
        logging.info("QOS gRPC server stopped.")


if __name__ == "__main__":
    run_server()


# Backward-compatible module entry point.
engine = QOSEngine()
