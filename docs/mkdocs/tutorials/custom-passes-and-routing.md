# Tutorial: Custom Compiler Passes, ZYZ Fusion & Lookahead Routing

This tutorial shows how QOS's middle-end optimizer (`qos_engine.optimizer`) compresses deep circuits using exact SU(2) synthesis, commutation-aware `CX` cancellation, dead-qubit compaction, and Rust lookahead routing.

---

## Step 1: Comparing Standard vs. `deep_optimize=True` Compilation

Standard compilation (`QOSEngine().compile(qasm)`) invokes adjacent self-inverse cancellation and `RZ` angle merging. Enabling `deep_optimize=True` additionally injects `CommutativeCXCancellationPass` and `OneQubitFusionPass`:

```python
from qos_engine import QOSEngine

qasm = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
s q[0];
t q[0];
rx(0.7) q[0];
ry(-0.3) q[0];
cx q[0], q[2];
z q[0];
x q[2];
cx q[0], q[2];
h q[1];
h q[1];
"""

engine = QOSEngine()
std_res = engine.compile(qasm, optimization_budget=2, deep_optimize=False)
deep_res = engine.compile(qasm, optimization_budget=2, deep_optimize=True)

print("Standard gate count:", len(std_res["gates"]))
print("Deep opt gate count:", len(deep_res["gates"]))
```

### What Happened Inside `deep_optimize=True`?

1. `H(q[1]) -> H(q[1])` canceled immediately via adjacent self-inverse elimination.
2. On `(q[0], q[2])`, `Z` on the control wire `q[0]` commutes cleanly past `CX`, and `X` on the target wire `q[2]` also commutes past `CX`! Both `CX` gates collided and canceled completely via `CommutativeCXCancellationPass`.
3. Every remaining non-trivial 1-qubit chain on `q[0]` (`H -> S -> T -> RX -> RY -> Z`) collapsed into at most three SU(2) rotations (`RZ -> RY -> RZ`) via `OneQubitFusionPass`.

---

## Step 2: Composing Your Own `OptimizationPass` Subclass

All optimizer passes conform to `qos_engine.optimizer.passes.OptimizationPass`:

```python
import copy
from typing import Any, Dict
from qos_engine.optimizer.passes import OptimizationPass, OptimizerPipeline
from qos_engine.optimizer.advanced_passes import DeadQubitEliminationPass

class StripIdentityPass(OptimizationPass):
    """Remove explicit identity ('I') gates and rebuild DAG edges."""

    @property
    def name(self) -> str:
        return "StripIdentity"

    def run(self, qernel: Dict[str, Any]) -> Dict[str, Any]:
        out = copy.deepcopy(qernel)
        kept = [g for g in out.get("gates", []) if g.get("gate_type") != "I"]
        # Re-index gate IDs cleanly
        for idx, g in enumerate(kept):
            g["gate_id"] = idx
        out["gates"] = kept
        return out

pipeline = OptimizerPipeline(optimization_budget=2)
pipeline.add_pass(StripIdentityPass(), index=0)
pipeline.add_pass(DeadQubitEliminationPass())
```

!!! tip "Keeping DAG Dependencies Consistent"
    Whenever a custom pass drops or reorders gates, recompute `dependencies` (as `OneQubitFusionPass`, `CommutativeCXCancellationPass`, and `DeadQubitEliminationPass` do with `_rebuild_dependencies`) so downstream C++ `QIR` critical-path metrics remain valid.

---

## Step 3: Validating Unitaries After Aggressive Rewriting

Always verify pure unitary equivalence (ignoring unobservable global phase for SU(2) synthesis, or checking exact element-wise identity for Clifford cancellation) using `qiskit.quantum_info.Operator` or `verify_small_circuits_equivalent`:

```python
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qos_engine import verify_small_circuits_equivalent

# Strict matrix equivalence (no global phase shift):
report = verify_small_circuits_equivalent(qc_before, qc_after)
assert report["equivalent"] is True

# Up-to-global-phase equivalence (valid after SU(2) ZYZ synthesis):
assert Operator(qc_before).equiv(Operator(qc_fused))
```

---

## Step 4: Invoking the Rust Lookahead SWAP Router Directly

You can benchmark how the Rust PyO3 extension routes arbitrary two-qubit gate edge lists over any hardware topology:

```python
import qos_compiler_core

# Heavy-hex-inspired 5-qubit tree edges [(q0, q1), ...]
topology_edges = [(0, 1), (1, 2), (2, 3), (1, 4)]
program_twoq_edges = [(0, 3), (4, 3), (0, 4)]

result = qos_compiler_core.route_lookahead(
    edges=topology_edges,
    gates=program_twoq_edges,
    num_qubits=5,
    lookahead_depth=5,
    decay_weight=0.5,
)
print("Inserted SWAPs:", result.swap_count)
print("Final qubit map:", result.final_mapping)
```

Compare against naive linear routing right from your terminal:

```bash
qos-cli test-agnostic --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; h q[0]; cx q[0], q[3]; cx q[1], q[2];'
```
