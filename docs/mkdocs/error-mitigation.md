# Error Mitigation, Timeline Profiling & Variational Sweeps

Near-term quantum processors suffer from three distinct error channels:

1. **Measurement (SPAM) Errors:** Bit-flip asymmetric or symmetric confusion when reading out computational basis states.
2. **Coherent & Stochastic Gate Infidelity:** Two-qubit entangling noise scaling with circuit depth.
3. **Idle Decoherence ($T_1 / T_2$):** Unscheduled idle windows where spectator qubits wait on slower two-qubit gates or global barriers.

`qos_engine.runtime` provides modular, backend-agnostic tools (`mitigator.py`, `profiler.py`, `variational.py`) to mitigate and diagnose all three channels.

---

## 1. Readout Error Mitigation (`ReadoutMitigator`)

### Mathematical Formulation

For a single physical qubit $q$ with bit-flip assignment error probability $e_q \in [0, 0.49]$, the $2 \times 2$ single-qubit assignment matrix maps prepared ideal probabilities $p_{\text{ideal}}$ to noisy observed probabilities $p_{\text{raw}}$:

$$
M_q = \begin{pmatrix} 1 - e_q & e_q \\ e_q & 1 - e_q \end{pmatrix}
$$

Across an $n$-qubit measured register $Q = (q_0, q_1, \dots, q_{n-1})$, `ReadoutMitigator.build_assignment_matrix()` constructs the tensor-product assignment matrix via Kronecker products:

$$
M = \bigotimes_{k=0}^{n-1} M_{q_k} \in \mathbb{R}^{2^n \times 2^n}
$$

To recover the underlying ideal state distribution from empirical bitstring counts, `ReadoutMitigator.mitigate()` solves the Moore-Penrose pseudoinverse system:

$$
\tilde{p} = M^{+} \, p_{\text{raw}}
$$

Because finite-shot sampling noise can introduce negative quasi-probabilities in $\tilde{p}$, `ReadoutMitigator` clips negative entries and re-normalizes onto the standard probability simplex:

$$
\hat{p}_i = \frac{\max(\tilde{p}_i, 0)}{\sum_j \max(\tilde{p}_j, 0)}, \qquad \sum_i \hat{p}_i = 1, \quad \hat{p}_i \ge 0
$$

!!! warning "Tensor Scaling Guard"
    Tensor matrix construction scales as $\mathcal{O}(4^n)$ elements. `ReadoutMitigator.build_assignment_matrix()` enforces a strict hard ceiling of $n \le 10$ qubits ($1024 \times 1024$) to avoid accidental memory exhaustion.

### Usage Example

```python
from qos_engine import IonQBackend, ReadoutMitigator

backend = IonQBackend(num_qubits=4, executor=my_executor)
cal = backend.get_calibration_data()

raw_counts = {"00": 820, "01": 60, "10": 50, "11": 70}
mitigator = ReadoutMitigator()
mitigated_probs = mitigator.mitigate(raw_counts, cal, physical_qubits=[0, 1])
print(mitigated_probs)
```

---

## 2. Zero-Noise Extrapolation (`ZeroNoiseExtrapolator`)

Zero-Noise Extrapolation (ZNE) deliberately amplifies circuit gate noise by known discrete factors $\lambda \in \{1, 3, 5, \dots\}$ and extrapolates observable expectation values back to the hypothetical zero-noise limit $\lambda \to 0$.

### Global Unitary Folding (`fold_circuit`)

Given a quantum circuit decomposed into unitary prefix $U$ and terminal measurements/resets $R$, `ZeroNoiseExtrapolator.fold_circuit(circuit, scale_factor)` strips measurements/barriers, computes the exact inverse unitary $U^\dagger$, and emits the odd-scaled folding sequence:

$$
U \;\longmapsto\; U \left( U^\dagger U \right)^k, \qquad \lambda = 2k + 1 \in \{1, 3, 5, \dots\}
$$

Logically $U^\dagger U = I$, so the ideal target unitary is unchanged, while physical two-qubit gate counts and hardware runtime scale by $\lambda$.

### Polynomial Richardson Extrapolation (`extrapolate`)

Given noisy expectation values $\{( \lambda_j, \langle O \rangle_{\lambda_j} )\}_{j=1}^{m}$, `ZeroNoiseExtrapolator.extrapolate(scale_factors, expectations, order=1)` fits a degree-$d$ polynomial ($d = \min(\text{order}, m - 1)$) using `numpy.polyfit` and evaluates at $\lambda = 0$:

$$
\langle O \rangle_{\text{ZNE}} = P_d(0) \approx \langle O \rangle_{\text{ideal}}
$$

```python
from qiskit import QuantumCircuit
from qos_engine import ZeroNoiseExtrapolator

qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure([0, 1], [0, 1])

folded_3 = ZeroNoiseExtrapolator.fold_circuit(qc, scale_factor=3)
folded_5 = ZeroNoiseExtrapolator.fold_circuit(qc, scale_factor=5)

zne_limit = ZeroNoiseExtrapolator.extrapolate(
    scale_factors=[1.0, 3.0, 5.0],
    expectations=[0.88, 0.72, 0.56],
    order=1,
)
# Exact linear extrapolation -> 0.96
```

---

## 3. ASAP Hardware Timeline & DD Profiler (`QubitTimelineProfiler`)

Transpiled gate counts alone fail to capture asymmetric idle times across physical wires—especially when a fast single-qubit wire waits behind multi-layer `CX`/`ECR` operations or a `barrier`.

### Scheduling Equations

For each physical instruction $g$ acting on physical qubits $Q_g$ with calibrated duration $d_g$ (ns) looked up as `f"{gate}_{q0}_{q1}"` $\to$ `gate` $\to$ `_FALLBACK_NS`:

$$
t_{\text{start}}(g) = \max_{q \in Q_g} \text{ready}[q], \qquad t_{\text{end}}(g) = t_{\text{start}}(g) + d_g
$$

For each qubit $q \in Q_g$, if $t_{\text{start}}(g) - \text{ready}[q] > 10^{-9}\,\text{ns}$, an `IdleWindow(qubit=q, start_ns=ready[q], end_ns=t_start(g))` is recorded. At circuit completion ($T_{\text{crit}} = \max_q \text{ready}[q]$), trailing idle gaps are also captured.

### Utilization & Dynamical Decoupling (DD) Selection

`TimelineProfile` computes hardware parallelism utilization across $N_{\text{active}}$ active qubits:

$$
\eta_{\text{parallel}} = \min\!\left(1.0,\; \frac{\sum_g d_g \lvert Q_g \rvert}{T_{\text{crit}} \cdot N_{\text{active}}}\right)
$$

Every `IdleWindow` with duration $\Delta t \ge \tau_{\text{DD}}$ (`dd_threshold_ns`, default `400.0` ns) receives a structured DD insertion recommendation:

| Condition | Recommended DD Sequence | Target Suppression |
| :--- | :--- | :--- |
| $\tau_{\text{DD}} \le \Delta t < 2\,\tau_{\text{DD}}$ | `CPMG` ($\pi_x - \pi_x$) | Low-frequency $Z$-dephasing ($T_2^*$) |
| $\Delta t \ge 2\,\tau_{\text{DD}}$ | `XY4` ($\pi_x - \pi_y - \pi_x - \pi_y$) | General axis errors & $T_2$ noise |

### CLI Inspection

```bash
qos-cli profile --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; h q[0]; cx q[0], q[1]; cx q[0], q[1]; barrier q; x q[3];'
qos-cli mitigate --qasm 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
```

---

## 4. Variational Batch Runner (`VariationalBatchRunner`)

For VQE, QAOA, and hardware-efficient ansatz sweeps, `VariationalBatchRunner` binds parameter dictionaries over a symbolic Qiskit `QuantumCircuit`, auto-appends measurements if `num_clbits == 0`, transpiles and executes each point through any `QuantumBackend`, applies `ReadoutMitigator` SPAM inversion when `use_readout_mitigation=True`, and computes the multi-qubit $Z$-parity expectation value:

$$
\langle Z^{\otimes n} \rangle = \sum_{x \in \{0,1\}^n} (-1)^{\text{wt}(x)} \, \hat{p}(x)
$$

where $\text{wt}(x)$ is the Hamming weight (`bits.count("1")`). See [End-to-End VQE + ZNE Tutorial](tutorials/vqe-and-zne.md) for a complete runnable workflow.
