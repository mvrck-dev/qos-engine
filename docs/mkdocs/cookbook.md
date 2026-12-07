# Hands-On Cookbook & Live Operations Guide

This guide provides complete, copy-pasteable Python and CLI recipes demonstrating how to **actually build, extend, inspect, and perform operations** with `qos-engine`.

---

## Recipe 1: Parse OpenQASM 3.0, Inspect C++ QIR & Export Graphviz DOT

```python
from qos_engine import QOSEngine
from qos_engine.ir.native import to_native_qernel

qasm3 = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
"""

engine = QOSEngine()
qernel = engine.compile(qasm3, optimization_budget=2)

# Bridge Python dict -> C++17 qos_ir_core Qernel
native = to_native_qernel(qernel)
if native is not None:
    print("Static Props:", native.static_properties)
    print("Parallel Layers:", native.qir.get_layers())
    print("Critical Path Gate IDs:", native.qir.get_critical_path())
    print("Cut Candidates (weight=1):", native.refined_qir.get_cut_candidates())
    print("\nGraphviz DOT:\n" + native.qir.to_dot())
```

Or run the equivalent directly from CLI:

```bash
qos-cli test-qir --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; h q[0]; cx q[0],q[1]; cx q[1],q[2];'
```

---

## Recipe 2: Write & Inject a Custom `AnalysisPass` and `OptimizationPass`

```python
from typing import Any, Dict
from qos_engine.frontend.adapters.qiskit_adapter import QiskitAdapter
from qos_engine.frontend.analyzer import AnalysisPass, Analyzer
from qos_engine.optimizer.passes import OptimizationPass, OptimizerPipeline
from qiskit import QuantumCircuit


class NonCliffordCountPass(AnalysisPass):
    """Count T / T_DG / arbitrary-angle rotation gates."""

    def run(self, qernel_data: Dict[str, Any]) -> Dict[str, Any]:
        non_clifford = {"T", "T_DG", "TDG", "RX", "RY", "RZ"}
        qernel_data["non_clifford_count"] = sum(
            1 for g in qernel_data.get("gates", []) if g.get("gate_type") in non_clifford
        )
        return qernel_data


class StripBarriersPass(OptimizationPass):
    @property
    def name(self) -> str:
        return "StripBarriers"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        removed = {g["gate_id"] for g in qernel.get("gates", []) if g.get("gate_type") == "BARRIER"}
        qernel["gates"] = [g for g in qernel.get("gates", []) if g["gate_id"] not in removed]
        qernel["dependencies"] = [
            (a, b) for (a, b) in qernel.get("dependencies", []) if a not in removed and b not in removed
        ]
        return qernel


qc = QuantumCircuit(2)
qc.t(0)
qc.barrier()
qc.rz(0.4, 1)

analyzer = Analyzer()
analyzer.add_pass(NonCliffordCountPass())
enriched = analyzer.analyze(QiskitAdapter().convert(qc))

opt = OptimizerPipeline(optimization_budget=2)
opt.add_pass(StripBarriersPass(), index=0)
final_qernel = opt.run(enriched)
print("Non-Clifford gates:", final_qernel["non_clifford_count"], "Remaining gates:", final_qernel["gate_count"])
```

---

## Recipe 3: Multi-Vendor Fidelity Ranking (IBM vs. IonQ)

Compare the **exact same circuit** across a linear superconducting chip and an all-to-all trapped-ion device using `Estimator.estimate_across_backends()` and `BackendRegistry`:

```python
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qos_engine import IBMRuntimeBackend, IonQBackend, QOSEngine
from qos_engine.runtime.estimator import Estimator
from qos_engine.virtualizer.backends.registry import BackendRegistry

qc = QuantumCircuit(4)
qc.h(0)
qc.cx(0, 3)
qc.cx(1, 2)

ibm_linear = IBMRuntimeBackend.from_backend(
    GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=1)
)
ionq = IonQBackend(num_qubits=11, executor=lambda phys, shots: {"0000": shots})

registry = BackendRegistry()
registry.register_many([ibm_linear, ionq])

qernel = QOSEngine().compile_circuit(qc)
est = Estimator()

for name in registry.names():
    backend = registry.get(name)
    assert backend is not None
    phys = backend.transpile(qc, optimization_level=2)
    f = est.estimate(qernel, backend.get_calibration_data(), phys.logical_to_physical)
    print(f"{name:22s} | swaps={phys.swap_count} | depth={phys.depth} | F={f.estimated_fidelity:.4f} (dominant={f.dominant_error_source})")
```

---

## Recipe 4: Cut a Circuit Across Bridges, Partition & Knit Results

```python
from qos_engine import QOSEngine
from qos_engine.runtime.knitter import Knitter, KnitTask

# Weight-1 CX bridge between q[1] and q[2] gets tagged by CircuitCutterPass
qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[4]; h q[0]; cx q[0],q[1]; cx q[1],q[2]; h q[2]; cx q[2],q[3];'
sub_qernels = QOSEngine().compile_and_partition(qasm, optimization_budget=2)

for sq in sub_qernels:
    print(f"Partition {sq['id']}: {sq['num_qubits']} qubits (orig {sq['qubit_map']}), {len(sq['gates'])} gates")

# Recombine partial measurement counts using Map-Reduce tensor product
with Knitter(num_workers=2) as knitter:
    joint = knitter.knit(
        [
            KnitTask(sub_qernels[0]["id"], {"00": 500, "11": 500}, num_qubits=2, cut_index=0),
            KnitTask(sub_qernels[1]["id"], {"00": 750, "11": 250}, num_qubits=2, cut_index=1),
        ],
        original_num_qubits=4,
    )
print("Knitted joint probabilities:", joint)
```

---

## Recipe 5: Spatial Multi-Programming + Unbundling

Pack two independent 2-qubit circuits onto disjoint regions of a 5-qubit linear QPU:

```python
import asyncio
from qos_engine.runtime.knitter import Knitter
from qos_engine.runtime.multi_programmer import HardwareTopology
from qos_engine.scheduler import HRRNScheduler

async def pack_and_unbundle():
    hw = HardwareTopology()
    hw.num_qubits = 5
    hw.coupling_map = [(0, 1), (1, 2), (2, 3), (3, 4)]
    hw.readout_errors, hw.gate_errors, hw.t2_times_us = [0.01] * 5, [0.02] * 5, [100.0] * 5
    hw.backend_name = "linear_5q"

    sched = HRRNScheduler()
    await sched.submit("job_bell_1", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')
    await sched.submit("job_bell_2", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];')

    bundles = sched.bundle_jobs(hw, compat_threshold=0.5)
    print("Spatial bundles:", bundles)

    # Unbundle a combined 4-qubit measurement shot dictionary back to 2+2 qubits:
    r1, r2 = Knitter().unbundle({"0011": 400, "1100": 600}, qernel_sizes=[2, 2])
    print("Unbundled counts:", r1, r2)

asyncio.run(pack_and_unbundle())
```

---

## Recipe 6: Live gRPC Operations & Real-Time Queue Monitoring

```bash
# Terminal 1: Start gRPC kernel + HRRN dispatch worker
qos-cli serve --listen [::]:50051

# Terminal 2: Submit jobs & monitor live
qos-cli submit --circuit my_circuit.qasm --host 127.0.0.1:50051
qos-cli top --host 127.0.0.1:50051 --interval 0.5

# Or run the all-in-one self-contained live suite:
qos-cli live --jobs 12
```
