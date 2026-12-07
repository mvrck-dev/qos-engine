"""Legacy-compatible HRRN queue scheduler with strict HAL-safe routing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .frontend.adapters.openqasm_adapter import OpenQASMAdapter
from .frontend.analyzer import Analyzer
from .parser import QASMParser
from .runtime.multi_programmer import HardwareTopology, MultiProgrammer, QernelDescriptor
from .topology import TopologyRouter


@dataclass
class Job:
    """Queued quantum circuit job tracked by :class:`HRRNScheduler`."""

    id: str
    qasm_str: str
    arrival_time: float
    status: str = "QUEUED"
    service_time: float = 0.0
    qernel_data: Dict[str, Any] = field(default_factory=dict)


class HRRNScheduler:
    """Async Highest Response Ratio Next (HRRN) job queue.

    Optionally accepts an explicit :class:`~qos_engine.topology.TopologyRouter`
    backed by a real hardware target. No implicit fake backend is constructed.
    """

    def __init__(self, router: Optional[TopologyRouter] = None) -> None:
        self.queue: List[Job] = []
        self.completed: List[Job] = []
        self.router = router
        self._lock = asyncio.Lock()
        self._qasm_adapter = OpenQASMAdapter(strict_qasm3=False)
        self._analyzer = Analyzer()
        self._running = False
        self.total_submitted: int = 0
        self.cancelled_count: int = 0

    async def submit(self, job_id: str, qasm_str: str) -> Job:
        """Parse, profile, and enqueue a circuit under the HRRN lock."""
        try:
            raw_qernel = self._qasm_adapter.convert(qasm_str)
            analyzed = self._analyzer.analyze(raw_qernel)
            depth = max(int(analyzed.get("critical_path_length", 1)), 1)
            total_gates = len(analyzed.get("gates", []))
            qernel_data = analyzed
        except Exception:
            parser = QASMParser(qasm_str)
            prof = parser.profile()
            depth = int(prof["depth"])
            total_gates = int(prof["total_gates"])
            qernel_data = prof

        job = Job(
            id=job_id,
            qasm_str=qasm_str,
            arrival_time=time.time(),
            service_time=max((depth * 0.1) + (total_gates * 0.05), 0.1),
            qernel_data=qernel_data,
        )
        async with self._lock:
            self.queue.append(job)
            self.total_submitted += 1
        return job

    @staticmethod
    def response_ratio(job: Job, current_time: float) -> float:
        """Compute HRRN priority ``R = (W + S) / S``."""
        wait = max(0.0, current_time - job.arrival_time)
        service = max(job.service_time, 1e-9)
        return (wait + service) / service

    def get_next(self, current_time: Optional[float] = None) -> Optional[Job]:
        """Pop and return the queued job with the highest HRRN ratio."""
        if not self.queue:
            return None
        curr = time.time() if current_time is None else current_time
        self.queue.sort(key=lambda j: self.response_ratio(j, curr), reverse=True)
        return self.queue.pop(0)

    async def process_once(self) -> Optional[Job]:
        """Dispatch the highest-priority queued job and archive it."""
        async with self._lock:
            job = self.get_next()
            if job is None:
                return None
            job.status = "RUNNING"

        try:
            if self.router is not None:
                parser = QASMParser(job.qasm_str)
                self.router.route(parser.circuit)
            job.status = "COMPLETED"
        except Exception:
            job.status = "FAILED"

        async with self._lock:
            self.completed.append(job)
        return job

    async def run(self, poll_interval_s: float = 0.05) -> None:
        """Continuously process queued jobs until :meth:`stop` is called."""
        self._running = True
        while self._running:
            processed = await self.process_once()
            if processed is None:
                await asyncio.sleep(poll_interval_s)

    def bundle_jobs(self, topology: Any, compat_threshold: float = 0.6) -> List[List[str]]:
        """Group currently queued jobs into spatially multiplexed bundles via C++ ``qos_mp_core``."""
        if not self.queue or MultiProgrammer is None or QernelDescriptor is None:
            return [[j.id] for j in self.queue]
        if not isinstance(topology, HardwareTopology):
            raise TypeError("topology must be a qos_mp_core.HardwareTopology instance")

        descriptors: List[Any] = []
        for job in self.queue:
            desc = QernelDescriptor()
            desc.id = job.id
            desc.num_qubits = max(int(job.qernel_data.get("num_qubits", 1)), 1)
            crit_len = int(job.qernel_data.get("critical_path_length", job.qernel_data.get("depth", 1)))
            desc.depth = float(max(crit_len, 1))
            desc.entanglement_ratio = float(job.qernel_data.get("entanglement_ratio", 0.0))
            total_gates = max(len(job.qernel_data.get("gates", [])), 1)
            crit = max(desc.depth, 1.0)
            desc.parallelism = min(1.0, total_gates / (crit * max(desc.num_qubits, 1)))
            descriptors.append(desc)

        mp = MultiProgrammer(topology, compat_threshold=compat_threshold)
        return mp.bundle(descriptors)

    async def cancel_job(self, job_id: str) -> tuple[bool, str]:
        """Cancel a pending job if still queued; returns ``(cancelled, status)``."""
        async with self._lock:
            for idx, job in enumerate(self.queue):
                if job.id == job_id:
                    job.status = "CANCELLED"
                    self.queue.pop(idx)
                    self.completed.append(job)
                    self.cancelled_count += 1
                    return True, "CANCELLED"
            for job in self.completed:
                if job.id == job_id:
                    return False, job.status
        return False, "NOT_FOUND"

    async def get_metrics(self) -> Dict[str, Any]:
        """Return consistent aggregate queue & throughput counters."""
        async with self._lock:
            pending = len(self.queue)
            completed_ok = sum(1 for j in self.completed if j.status == "COMPLETED")
            failed = sum(1 for j in self.completed if j.status == "FAILED")
            all_jobs = self.queue + self.completed
            avg_service = (
                sum(j.service_time for j in all_jobs) / len(all_jobs)
                if all_jobs
                else 0.0
            )
            return {
                "pending_count": pending,
                "completed_count": completed_ok,
                "failed_count": failed,
                "cancelled_count": self.cancelled_count,
                "total_submitted": self.total_submitted,
                "avg_service_time_s": avg_service,
            }

    def stop(self) -> None:
        """Stop the background scheduling loop."""
        self._running = False
