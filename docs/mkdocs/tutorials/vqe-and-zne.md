# Tutorial: End-to-End VQE Sweep with Mitigation & Profiling

This step-by-step tutorial walks through executing a parameterized variational quantum circuit using QOS HAL backends, mitigating SPAM readout bias with `ReadoutMitigator`, scaling noise with `ZeroNoiseExtrapolator`, and analyzing idle decoherence windows using `QubitTimelineProfiler`.

---

## Step 1: Define a Parameterized Variational Circuit

Construct a 2-qubit parity ansatz with a symbolic Qiskit `Parameter`:

```python
import math
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

theta = Parameter("theta")
ansatz = QuantumCircuit(2, 2)
ansatz.rx(theta, 0)
ansatz.cx(0, 1)
ansatz.measure([0, 1], [0, 1])
```

Note that for parity measurement $\langle Z_0 Z_1 \rangle = \langle \psi(\theta) | Z \otimes Z | \psi(\theta) \rangle$:

- At $\theta = 0$, the ideal state is $\lvert 00 \rangle \implies \langle Z_0 Z_1 \rangle = +1$.
- At $\theta = \pi$, the ideal state is $\lvert 11 \rangle$? Wait: `rx(pi) |0> = -i|1>`, then `cx(0,1)` flips qubit 1 too $\implies \lvert 11 \rangle$, whose parity $(-1)^2 = +1$! Whereas `ansatz` **without** `cx` (single qubit `rx(theta)`) gives $\lvert 1 \rangle$ with $\langle Z \rangle = -1$, and with `cx(0,1)` + `x(1)` we get $\lvert 01 \rangle$ vs $\lvert 10 \rangle$ parity flips. Let's inspect both `VariationalBatchRunner` and single-qubit Z sweep below!

For clarity, let's place an asymmetric excitation on qubit 0 only before measuring parity:

```python
vqe = QuantumCircuit(2, 2)
vqe.rx(theta, 0)
vqe.cx(0, 1)
vqe.x(1)          # |00> -> rx(0) -> (c|01> - is|10>) after CX+X!
vqe.measure([0, 1], [0, 1])
```

Wait—even better: verify the state directly! If `rx(theta)` on qubit 0 creates $\cos(\theta/2)\lvert 0 \rangle - i\sin(\theta/2)\lvert 1 \rangle$, then `x(1)` flips qubit 1 unconditionally $\implies \cos(\theta/2)\lvert 01 \rangle - i\sin(\theta/2)\lvert 10 \rangle$, whereas if we flip **without** `x(1)`, just `rx(theta, 0)` on a 1-qubit ansatz measures $\langle Z_0 \rangle = \cos(\theta)$ cleanly! Let's use the clean 1-qubit variational rotation:

```python
theta = Parameter("theta")
vqe = QuantumCircuit(1, 1)
vqe.rx(theta, 0)
vqe.measure(0, 0)
```

---

## Step 2: Run the Parameter Sweep Across a Hardware HAL Backend

Here we inject an explicit noisy SPAM executor modeling 4% symmetric measurement bit-flip error (`IonQBackend` requires an explicit `executor` or `IONQ_API_KEY` + live network):

```python
from qos_engine import IonQBackend, VariationalBatchRunner

def noisy_spam_executor(phys_circuit, shots: int) -> dict[str, int]:
    angle = float(phys_circuit.instructions[0]["params"][0])
    ideal_p0 = math.cos(angle / 2.0) ** 2
    # Apply 4% readout confusion noise matching CalibrationData
    e = 0.04
    noisy_p0 = (1.0 - e) * ideal_p0 + e * (1.0 - ideal_p0)
    c0 = int(round(noisy_p0 * shots))
    return {"0": c0, "1": shots - c0}

backend = IonQBackend(num_qubits=4, executor=noisy_spam_executor)
runner = VariationalBatchRunner(backend, use_readout_mitigation=True)

grid = [{"theta": 0.0}, {"theta": math.pi / 2}, {"theta": math.pi}]
results = runner.run_sweep(vqe, param_grid=grid, shots=2000)

for pt in results:
    print(f"theta={pt.parameters['theta']:.2f}  raw={pt.raw_counts}  mitigated_<Z>={pt.expectation_z_parity:+.4f}")
```

Look at what happens internally inside `runner.run_sweep`:
1. Each `{"theta": val}` binds cleanly via `template.assign_parameters(..., inplace=False)`.
2. `backend.transpile(bound)` lowers to `PhysicalCircuit` and preserves `logical_to_physical`.
3. `backend.execute(physical, shots)` retrieves shot counts.
4. `ReadoutMitigator.mitigate(counts, calibration)` inverts the calibrated confusion matrix $M_q^{-1}$ so $\langle Z \rangle_{\theta=0}$ recovers $\approx +1.0$ instead of $+0.92$, and $\langle Z \rangle_{\theta=\pi}$ recovers $\approx -1.0$.

---

## Step 3: Amplify & Extrapolate Depolarizing Noise with ZNE

Next, create depth-scaled circuits for $\lambda \in \{1, 3, 5\}$ using unitary folding on a 2-qubit Bell circuit and extrapolate to $\lambda = 0$:

```python
from qos_engine import ZeroNoiseExtrapolator

bell = QuantumCircuit(2, 2)
bell.h(0)
bell.cx(0, 1)
bell.measure([0, 1], [0, 1])

folded_1 = ZeroNoiseExtrapolator.fold_circuit(bell, scale_factor=1)
folded_3 = ZeroNoiseExtrapolator.fold_circuit(bell, scale_factor=3)
folded_5 = ZeroNoiseExtrapolator.fold_circuit(bell, scale_factor=5)

print("Depths (lambda=1,3,5):", folded_1.depth(), folded_3.depth(), folded_5.depth())

# Suppose measured expectation decays linearly under depolarizing gate noise:
measured_zz = [0.89, 0.77, 0.65]
ideal_zz_est = ZeroNoiseExtrapolator.extrapolate([1.0, 3.0, 5.0], measured_zz, order=1)
print(f"ZNE Zero-Noise Limit <ZZ>: {ideal_zz_est:.4f}")  # -> 0.9500
```

---

## Step 4: Inspect ASAP Execution Timing & Dynamical Decoupling

Before sending any circuit to superconducting hardware, profile its physical ASAP nanosecond timeline to catch unshielded idle windows:

```python
from qos_engine import IBMRuntimeBackend, QubitTimelineProfiler
from qiskit.providers.fake_provider import GenericBackendV2

ibm = IBMRuntimeBackend.from_backend(
    GenericBackendV2(num_qubits=5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=7)
)

wide = QuantumCircuit(4)
wide.h(0)
wide.cx(0, 1)
wide.cx(0, 1)
wide.barrier()
wide.x(3)

phys = ibm.transpile(wide, optimization_level=2)
profile = QubitTimelineProfiler(dd_threshold_ns=250.0).profile(phys, ibm.get_calibration_data())

print(f"Critical path: {profile.critical_path_ns:.1f} ns")
print(f"Utilization:   {profile.parallelism_utilization * 100:.1f}%")
for hint in profile.dd_hints:
    print("DD Hint:", hint)
```

Or run directly from the shell:

```bash
qos-cli profile --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; h q[0]; cx q[0], q[1]; barrier q; x q[3];'
qos-cli mitigate --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
```
