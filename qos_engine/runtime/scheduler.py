"""
qos_engine.runtime.scheduler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
QOS Scheduler — QOS paper Section 8.3.

The scheduler maintains an async job queue and selects which job to
dispatch next using a pluggable :class:`SchedulingPolicy`.

Two policies are provided out of the box:

* :class:`HRRNPolicy`    — Highest Response Ratio Next
* :class:`FormulaPolicy` — Paper Eq. 1 scoring function

Architecture
------------
Jobs are submitted via :meth:`Scheduler.submit` from any async context.
The main scheduling loop (:meth:`Scheduler.run`) is an ``asyncio`` task
that continuously selects the best candidate job using the active policy,
assigns it to a backend, executes it, and marks it completed.

All queue mutations are protected by an :class:`asyncio.Lock`.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Job data class
# ---------------------------------------------------------------------------


@dataclass
class ScheduledJob:
    """A single Qernel job managed by the scheduler.

    Attributes
    ----------
    id:
        Unique job identifier (auto-generated UUID if not supplied).
    qernel_data:
        Qernel dictionary as produced by the frontend analyzer.
    arrival_time:
        Wall-clock timestamp (``time.monotonic()``) when the job was
        submitted.
    estimated_fidelity:
        Fidelity prediction from the :class:`~qos_engine.runtime.estimator.Estimator`.
    estimated_execution_time_ns:
        Predicted circuit execution time in nanoseconds.
    assigned_backend:
        Name of the QPU assigned to this job (set by the scheduler).
    status:
        Lifecycle state — one of ``QUEUED``, ``BUNDLING``, ``RUNNING``,
        ``COMPLETED``, ``FAILED``.
    result:
        Execution result dict once the job completes, else ``None``.
    utilization:
        Fraction of QPU qubits consumed by this job, in (0, 1].
    """

    id: str
    qernel_data: Dict[str, Any]
    arrival_time: float
    estimated_fidelity: float
    estimated_execution_time_ns: float
    assigned_backend: Optional[str] = None
    status: str = "QUEUED"      # QUEUED | BUNDLING | RUNNING | COMPLETED | FAILED
    result: Optional[Dict[str, Any]] = None
    utilization: float = 0.0


# ---------------------------------------------------------------------------
# Scheduling policies
# ---------------------------------------------------------------------------

class SchedulingPolicy(ABC):
    """Abstract base class for scheduler policies.

    A policy encapsulates the logic for choosing the next job to dispatch
    from the waiting queue.
    """

    @abstractmethod
    def select_next(
        self,
        queue: List[ScheduledJob],
        current_time: float,
    ) -> Optional[ScheduledJob]:
        """Select the next job to execute.

        Parameters
        ----------
        queue:
            All jobs currently in ``QUEUED`` status.
        current_time:
            Current wall-clock time (``time.monotonic()``).

        Returns
        -------
        Optional[ScheduledJob]
            The chosen job, or ``None`` if the queue is empty.
        """


class HRRNPolicy(SchedulingPolicy):
    """Highest Response Ratio Next (HRRN) scheduling policy.

    Selects the job with the highest response ratio:

        R = (W + S) / S

    where

    * **W** = waiting time  (``current_time − arrival_time``)
    * **S** = estimated service time (``estimated_execution_time_ns``)

    HRRN prevents starvation: as a job waits longer its ratio grows
    monotonically even if its service time is large.
    """

    def select_next(
        self,
        queue: List[ScheduledJob],
        current_time: float,
    ) -> Optional[ScheduledJob]:
        """Return the job with the highest HRRN ratio."""
        if not queue:
            return None

        def _hrrn_ratio(job: ScheduledJob) -> float:
            wait_s = current_time - job.arrival_time
            # Service time in seconds; guard against zero
            service_s = max(job.estimated_execution_time_ns * 1e-9, 1e-9)
            return (wait_s + service_s) / service_s

        return max(queue, key=_hrrn_ratio)


class FormulaPolicy(SchedulingPolicy):
    """Paper Equation 1 scoring policy.

    Scores each candidate backend–job assignment using:

        Score = c · (f₂ − f₁)/f₁  −  (1−c) · (t₂ − t₁)/t₁
                + β · (u₂ − u₁)/u₁

    where

    * *f* = estimated fidelity
    * *t* = estimated waiting time (time until the job can start)
    * *u* = QPU utilization (qubit fraction consumed)
    * *c* = fidelity weight (default 0.5)
    * *β* = utilization weight (default 0.5)

    The job with the highest score relative to the current baseline is
    selected next.

    Parameters
    ----------
    c:
        Weight balancing fidelity vs waiting time, in [0, 1].
        ``c = 1`` is pure fidelity; ``c = 0`` is pure waiting time.
    beta:
        Weight on the utilization term, in [0, ∞).
    """

    def __init__(self, c: float = 0.5, beta: float = 0.5) -> None:
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"c must be in [0, 1], got {c!r}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta!r}")
        self.c = c
        self.beta = beta

    def select_next(
        self,
        queue: List[ScheduledJob],
        current_time: float,
    ) -> Optional[ScheduledJob]:
        """Select the job with the highest formula score.

        The first job in the queue acts as the baseline reference (f₁, t₁,
        u₁).  Every other job is scored relative to that baseline and the
        job with the highest score is returned.  If two jobs are equivalent,
        the earlier arrival wins (FIFO tie-break).
        """
        if not queue:
            return None
        if len(queue) == 1:
            return queue[0]

        # Use the longest-waiting job as the baseline reference
        baseline = min(queue, key=lambda j: j.arrival_time)

        best_job = baseline
        best_score = 0.0  # baseline scores 0 against itself

        for job in queue:
            if job is baseline:
                continue
            score = self._score(baseline, job, current_time)
            if score > best_score:
                best_score = score
                best_job = job

        return best_job

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _score(
        self,
        ref: ScheduledJob,
        candidate: ScheduledJob,
        current_time: float,
    ) -> float:
        """Compute the paper Eq. 1 score for *candidate* vs *ref*."""
        f1 = max(ref.estimated_fidelity, 1e-9)
        f2 = max(candidate.estimated_fidelity, 1e-9)

        t1 = max(current_time - ref.arrival_time, 1e-9)
        t2 = max(current_time - candidate.arrival_time, 1e-9)

        u1 = max(ref.utilization, 1e-9)
        u2 = max(candidate.utilization, 1e-9)

        fidelity_term = self.c * (f2 - f1) / f1
        wait_term = (1.0 - self.c) * (t2 - t1) / t1
        util_term = self.beta * (u2 - u1) / u1

        return fidelity_term - wait_term + util_term


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------

class Scheduler:
    """Async scheduler that dispatches Qernel jobs to QPU backends.

    The scheduler is intentionally backend-agnostic.  It relies on the
    :attr:`backends` list (each carrying its own calibration data) and
    the :attr:`estimator` to choose the best QPU for every job.

    Parameters
    ----------
    policy:
        An instance of :class:`SchedulingPolicy` that controls dispatch order.
    backends:
        List of QPU backend / HAL objects.  Each must expose a
        ``name`` attribute and a ``calibration`` attribute.
    estimator:
        A :class:`~qos_engine.runtime.estimator.Estimator` instance used to
        predict fidelity and select the best QPU per job.
    poll_interval_s:
        How long the scheduling loop sleeps between iterations when the
        queue is empty (seconds).

    Attributes
    ----------
    queue:
        Jobs waiting to be dispatched.
    completed:
        Jobs that have finished (either ``COMPLETED`` or ``FAILED``).
    """

    def __init__(
        self,
        policy: SchedulingPolicy,
        backends: List[Any],
        estimator: Any,
        poll_interval_s: float = 0.05,
    ) -> None:
        self.policy = policy
        self.backends = backends
        self.estimator = estimator
        self._poll_interval_s = poll_interval_s

        self.queue: List[ScheduledJob] = []
        self.completed: List[ScheduledJob] = []

        self._lock: asyncio.Lock = asyncio.Lock()
        self._running: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def submit(
        self,
        job_id: Optional[str] = None,
        qernel_data: Optional[Dict[str, Any]] = None,
    ) -> ScheduledJob:
        """Submit a new job to the scheduling queue.

        This method is thread-safe (protected by an asyncio lock).

        Parameters
        ----------
        job_id:
            Optional explicit job identifier.  A UUID4 is generated when
            omitted.
        qernel_data:
            Qernel dictionary.  A default empty dict is used when omitted.

        Returns
        -------
        ScheduledJob
            The newly created job object (``status = 'QUEUED'``).
        """
        if qernel_data is None:
            qernel_data = {}
        if job_id is None:
            job_id = str(uuid.uuid4())

        # --- Fidelity & execution time estimation ---------------------
        estimates = self.estimator.estimate_across_backends(
            qernel_data, self.backends
        )

        if estimates:
            best = estimates[0]
            estimated_fidelity = best.estimated_fidelity
            preferred_backend: Optional[str] = best.backend_name
        else:
            estimated_fidelity = 0.0
            preferred_backend = None

        exec_time_ns = self._estimate_execution_time(qernel_data)

        # Compute utilization from qubit counts
        utilization = self._compute_utilization(qernel_data, preferred_backend)

        job = ScheduledJob(
            id=job_id,
            qernel_data=qernel_data,
            arrival_time=time.monotonic(),
            estimated_fidelity=estimated_fidelity,
            estimated_execution_time_ns=exec_time_ns,
            assigned_backend=preferred_backend,
            utilization=utilization,
        )

        async with self._lock:
            self.queue.append(job)

        logger.info(
            "Job submitted: id=%s backend=%s fidelity=%.4f exec_ns=%.0f",
            job_id, preferred_backend, estimated_fidelity, exec_time_ns,
        )
        return job

    async def run(self) -> None:
        """Main async scheduling loop.

        Continuously selects the highest-priority job from the queue,
        dispatches it to its assigned backend, and waits for the result.
        The loop runs until :meth:`stop` is called.

        The loop yields to the event loop after every iteration so that
        other coroutines (e.g. :meth:`submit`) can run concurrently.
        """
        self._running = True
        logger.info("Scheduler started with policy=%s", type(self.policy).__name__)

        while self._running:
            async with self._lock:
                queued = [j for j in self.queue if j.status == "QUEUED"]
                job = self.policy.select_next(queued, time.monotonic())

            if job is None:
                # Nothing to dispatch — yield and sleep
                await asyncio.sleep(self._poll_interval_s)
                continue

            async with self._lock:
                job.status = "RUNNING"

            logger.info("Dispatching job=%s to backend=%s", job.id, job.assigned_backend)

            try:
                result = await self._dispatch(job)
                async with self._lock:
                    job.result = result
                    job.status = "COMPLETED"
                    self.queue.remove(job)
                    self.completed.append(job)
                logger.info("Job completed: id=%s", job.id)

            except Exception as exc:
                async with self._lock:
                    job.status = "FAILED"
                    job.result = {"error": str(exc)}
                    self.queue.remove(job)
                    self.completed.append(job)
                logger.error("Job failed: id=%s error=%s", job.id, exc)

            # Yield to the event loop
            await asyncio.sleep(0)

        logger.info("Scheduler stopped.")

    def stop(self) -> None:
        """Signal the scheduling loop to exit after the current job."""
        self._running = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _dispatch(self, job: ScheduledJob) -> Dict[str, Any]:
        """Dispatch a job to its assigned backend and return the result.

        The backend is looked up by name from :attr:`backends`.  If the
        backend exposes an async ``run`` coroutine it is awaited; otherwise
        a synchronous ``run`` call is wrapped with
        :func:`asyncio.to_thread`.

        Parameters
        ----------
        job:
            The job to execute.

        Returns
        -------
        Dict[str, Any]
            Raw result dictionary from the backend.
        """
        backend = self._find_backend(job.assigned_backend)
        if backend is None:
            raise RuntimeError(
                f"No backend found with name '{job.assigned_backend}'"
            )

        if asyncio.iscoroutinefunction(getattr(backend, "run", None)):
            result = await backend.run(job.qernel_data)
        else:
            result = await asyncio.to_thread(backend.run, job.qernel_data)

        return result if isinstance(result, dict) else {"raw": result}

    def _find_backend(self, name: Optional[str]) -> Optional[Any]:
        """Retrieve a backend by its ``name`` attribute."""
        if not self.backends:
            return None
        if name is None:
            return self.backends[0]
        for backend in self.backends:
            if getattr(backend, "name", None) == name:
                return backend
        return None

    def _estimate_execution_time(self, qernel_data: Dict[str, Any]) -> float:
        """Estimate circuit execution time by traversing the critical path.

        When the Qernel contains a QIR DAG representation
        (``qernel_data["qir_dag"]``) this method sums gate durations along
        the critical (longest) path.  When the DAG is absent, a simpler
        sum over all gate counts × default durations is used as a fallback.

        Parameters
        ----------
        qernel_data:
            Qernel dictionary.  Relevant keys:
            ``"qir_dag"`` — adjacency list ``{node_id: {children}}``.
            ``"gate_durations"`` — ``{gate_name: ns}`` overrides.
            ``"gate_count"`` — ``{gate_name: count}`` fallback.

        Returns
        -------
        float
            Estimated execution time in nanoseconds.
        """
        _DEFAULTS: Dict[str, float] = {
            "cx": 300.0,  "cz": 300.0, "ecr": 350.0,
            "sx":  50.0,  "x":  50.0,  "rz":   0.0,
            "h":   50.0,  "t":  50.0,  "s":   50.0,
            "measure": 1000.0, "reset": 1000.0,
        }
        overrides: Dict[str, float] = qernel_data.get("gate_durations", {})

        def _gate_ns(name: str) -> float:
            name_l = name.lower()
            return overrides.get(name_l, _DEFAULTS.get(name_l, 100.0))

        # --- DAG critical-path (longest path) -------------------------
        qir_dag: Optional[Dict[str, Any]] = qernel_data.get("qir_dag")
        if qir_dag:
            # qir_dag is expected as:
            #   { node_id: {"gate": gate_name, "children": [node_id, ...]} }
            dist: Dict[str, float] = {}

            def _longest(node_id: str) -> float:
                if node_id in dist:
                    return dist[node_id]
                node = qir_dag.get(node_id, {})
                gate_dur = _gate_ns(node.get("gate", ""))
                children: List[str] = node.get("children", [])
                child_max = max((_longest(c) for c in children), default=0.0)
                dist[node_id] = gate_dur + child_max
                return dist[node_id]

            if qir_dag:
                return max((_longest(nid) for nid in qir_dag), default=0.0)

        # --- Fallback: serial sum over gate counts --------------------
        gate_count: Dict[str, int] = qernel_data.get("gate_count", {})
        total_ns = sum(
            _gate_ns(g) * cnt for g, cnt in gate_count.items() if cnt > 0
        )
        return total_ns

    def _compute_utilization(
        self,
        qernel_data: Dict[str, Any],
        backend_name: Optional[str],
    ) -> float:
        """Compute the fraction of QPU qubits consumed by this job.

        Parameters
        ----------
        qernel_data:
            Qernel dict.  ``"num_qubits"`` gives the circuit width.
        backend_name:
            Name of the target backend.

        Returns
        -------
        float
            Utilization in (0, 1].  Returns 1.0 if backend capacity is
            unknown.
        """
        circuit_qubits: int = qernel_data.get("num_qubits", 1)
        backend = self._find_backend(backend_name)
        backend_qubits: int = 1

        if backend is not None:
            # Try common attribute names for qubit count
            for attr in ("num_qubits", "n_qubits", "qubit_count"):
                val = getattr(backend, attr, None)
                if isinstance(val, int) and val > 0:
                    backend_qubits = val
                    break
            else:
                # Try calibration object
                calibration = getattr(backend, "calibration", None)
                if calibration is not None:
                    for attr in ("num_qubits", "n_qubits"):
                        val = getattr(calibration, attr, None)
                        if isinstance(val, int) and val > 0:
                            backend_qubits = val
                            break

        return min(1.0, circuit_qubits / max(backend_qubits, 1))
