# Quantum OS & Compiler Glossary

A quick reference of core architectural, algorithmic, and hardware concepts used throughout `qos-engine`.

---

## A–E

**Assignment Matrix ($M$)**
: Stochastic matrix of dimension $2^n \times 2^n$ modeling classical bit-flip confusion errors during qubit measurement. Built by `ReadoutMitigator.build_assignment_matrix()`.

**Circuit Cutting / Partitioning**
: Decomposing a wide or deeply entangled logical circuit along select two-qubit cut boundaries (`RefinedQIR.get_cut_candidates()` or `partition_cut_qernel()`) into smaller sub-circuits executed independently and stitched classically by `CircuitKnitter.knit()`.

**Coupling Map (`CouplingMap`)**
: Directed adjacency graph $(V, E)$ representing physical qubit pairs that natively support hardware 2-qubit entangling gates (`CX`, `CZ`, `ECR`). Topologies vary from 1D linear chains and 2D grids (`BraketBackend`) to heavy-hex graphs (`IBMRuntimeBackend`) and all-to-all cliques (`IonQBackend`).

**DAG (Directed Acyclic Graph)**
: Canonical dependency graph over quantum instructions. Enforced cycle-free at edge insertion time in C++17 (`qos_ir_core`) using reachable-ancestor BFS checks.

**Dead Qubit Elimination**
: Compiler pass (`DeadQubitEliminationPass`) identifying allocated logical qubits with zero touching gates and compacting remaining wires into dense indices $0 \dots k-1$.

**Dynamical Decoupling (DD)**
: Pulse sequences (`CPMG`, `XY4`) scheduled inside qubit idle windows exceeding a coherence threshold (`QubitTimelineProfiler`) to refocus low-frequency dephasing noise.

---

## F–M

**First-Fit Decreasing (FFD)**
: Spatial bin-packing heuristic implemented in C++ `qos_mp_core` (`MultiProgrammer::bundle`) that sorts queued workloads by qubit footprint descending and co-locates mutually compatible circuits onto disjoint hardware subgraphs.

**Global Unitary Folding**
: Noise amplification primitive $U \mapsto U (U^\dagger U)^k$ (`ZeroNoiseExtrapolator.fold_circuit`) preserving ideal logic while scaling physical gate depth by odd integer factor $\lambda = 2k + 1$.

**HAL (Hardware Abstraction Layer)**
: Vendor-neutral interface defined by `QuantumBackend`, `CouplingMap`, `CalibrationData`, and `PhysicalCircuit` in `qos_engine.virtualizer.hal`. Decouples all compiler and kernel logic from Qiskit, IonQ, or Braket SDK internals.

**HRRN (Highest Response Ratio Next)**
: Non-preemptive scheduling discipline prioritizing queued jobs via $R = (W + S) / S$, eliminating indefinite starvation of deep circuits while still favoring short workloads.

---

## P–Z

**Qernel**
: Standard QOS intermediate representation bundle combining parsed gate records (`gate_id`, `gate_type`, `control_qubits`, `target_qubits`, `params`), DAG dependency edges, criticality hotspot flags, and optional partition cut metadata.

**QIR (Quantum Intermediate Representation)**
: Both QOS's Python Qernel schema and the C++17 `QIR` / `RefinedQIR` classes in `qos_ir_core` (not to be confused with Microsoft QIR LLVM bitcode—though easily targeted via a custom QIR adapter).

**Richardson Extrapolation**
: Polynomial zero-noise estimation fitting noisy observables across discrete noise scale factors $\lambda \in \{1, 3, 5, \dots\}$ back to the $\lambda = 0$ intercept (`ZeroNoiseExtrapolator.extrapolate`).

**Simplex Projection**
: Non-negative clipping and $L_1$ normalization ($\sum_i \hat{p}_i = 1, \hat{p}_i \ge 0$) applied after $M^{-1} p_{\text{raw}}$ inversion in `ReadoutMitigator.mitigate()`.

**ZYZ Euler Decomposition**
: Canonical factorization of any special unitary matrix $V \in SU(2)$ into three rotations $R_z(\phi) R_y(\theta) R_z(\lambda)$ implemented inside `OneQubitFusionPass`.
