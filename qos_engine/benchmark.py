"""Comparative scheduling (HRRN vs FCFS) and linear SWAP routing benchmarks."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

from qos_engine import QOSEngine
from qos_engine.scheduler import HRRNScheduler, Job

BELL_QASM = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
GHZ_QASM = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; h q[0]; cx q[0],q[1]; cx q[1],q[2];'
DEEP_QASM = (
    'OPENQASM 2.0; include "qelib1.inc"; qreg q[5]; '
    + "h q[0]; cx q[0],q[4]; cx q[4],q[2]; cx q[2],q[1]; " * 4
)


def benchmark_routing_overhead() -> Tuple[int, int]:
    """Compare logical gate count vs inserted SWAPs on a 5-qubit linear coupling map."""
    import qos_compiler_core

    circuit = qos_compiler_core.NativeCircuit(5)
    circuit.add_gate("h", [0])
    circuit.add_gate("cx", [0, 4])
    circuit.add_gate("cx", [4, 1])
    logical = int(circuit.gate_count())
    swaps = int(circuit.route_linear([(0, 1), (1, 2), (2, 3), (3, 4)]))
    return logical, swaps


def benchmark_hrrn_vs_fcfs(num_jobs: int = 50) -> Dict[str, float]:
    """Compare simulated average and max wait time between FCFS and HRRN."""
    rng = random.Random(42)
    now = 1000.0
    jobs: List[Job] = []
    for i in range(num_jobs):
        qasm = rng.choice([BELL_QASM, GHZ_QASM, DEEP_QASM])
        service = 0.2 if qasm == BELL_QASM else (0.4 if qasm == GHZ_QASM else 2.5)
        jobs.append(Job(id=f"j-{i}", qasm_str=qasm, arrival_time=now + i * 0.05, service_time=service))

    # FCFS baseline
    fcfs_t = now
    fcfs_waits: List[float] = []
    for job in jobs:
        fcfs_t = max(fcfs_t, job.arrival_time)
        fcfs_waits.append(fcfs_t - job.arrival_time)
        fcfs_t += job.service_time

    # HRRN
    pending = list(jobs)
    hrrn_t = now
    hrrn_waits: List[float] = []
    while pending:
        ready = [job for job in pending if job.arrival_time <= hrrn_t]
        if not ready:
            hrrn_t = pending[0].arrival_time
            ready = [pending[0]]
        chosen = max(ready, key=lambda job: HRRNScheduler.response_ratio(job, hrrn_t))
        pending.remove(chosen)
        hrrn_waits.append(hrrn_t - chosen.arrival_time)
        hrrn_t += chosen.service_time

    fcfs_avg = sum(fcfs_waits) / len(fcfs_waits)
    fcfs_max = max(fcfs_waits)
    hrrn_avg = sum(hrrn_waits) / len(hrrn_waits)
    hrrn_max = max(hrrn_waits)
    print(f"FCFS avg wait={fcfs_avg:.3f}s, max={fcfs_max:.3f}s")
    print(f"HRRN avg wait={hrrn_avg:.3f}s, max={hrrn_max:.3f}s")
    return {
        "fcfs_avg_wait_s": fcfs_avg,
        "fcfs_max_wait_s": fcfs_max,
        "hrrn_avg_wait_s": hrrn_avg,
        "hrrn_max_wait_s": hrrn_max,
    }


async def run_experiment() -> None:
    """Run compilation, routing overhead, scheduler, and FCFS/HRRN benchmark."""
    print("=== QOS Engine Benchmark & Integration Experiment ===")
    qernel = QOSEngine().compile(GHZ_QASM, optimization_budget=2)
    print(f"Compiled GHZ Qernel -> qubits={qernel['num_qubits']}, ER={qernel['entanglement_ratio']:.3f}")

    logical, swaps = benchmark_routing_overhead()
    print(f"Linear 5q Routing -> logical_gates={logical}, inserted_swaps={swaps}")

    sched = HRRNScheduler()
    await sched.submit("bell-1", BELL_QASM)
    await sched.submit("ghz-1", GHZ_QASM)
    await sched.process_once()
    print(f"Scheduler queue={len(sched.queue)}, completed={len(sched.completed)}")

    benchmark_hrrn_vs_fcfs(50)
