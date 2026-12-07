# Runtime Kernel: Estimator, Scheduler, Bundler & Knitter Internals

## 1. Analytic Fidelity Estimator (`qos_engine/runtime/estimator.py`)

`Estimator` computes static pre-execution fidelity without invoking noisy statevector simulation:

$$
F_{\text{total}} = \text{clamp}\!\left(F_{\text{readout}} \cdot F_{\text{gate}} \cdot F_{\text{decoherence}},\ 0,\ 1\right)
$$

### Internal Computation Steps
1. **Execution Time Inference (`_infer_execution_time_ns`):** Uses `qernel_data["execution_time_ns"]` when available; otherwise sums gate durations using `calibration.gate_duration(gate, qubits)` with superconducting fallbacks (`cx/cz = 300ns`, `ecr = 350ns`, `sx/x/h/s/t = 50ns`, `rz/id = 0ns` virtual Z-gates, `measure/reset = 1000ns`).
2. **Readout Term:** $F_{\text{readout}} = \prod_{q \in \text{used\_physical}} (1 - \varepsilon_{\text{readout}}(q))$.
3. **Gate Error Term:** Skips zero-error virtual/bookkeeping gates (`{"barrier", "snapshot", "id", "rz"}`). For 2-qubit gates (`cx`, `cz`, `ecr`, `rzx`, `rxx`, `swap`, `iswap`, `cp`), averages calibration errors over adjacent physical pairs (`_average_2q_error`, 1% fallback); for 1-qubit gates, averages per-qubit errors (`_average_1q_error`, 0.1% fallback).
4. **Decoherence Term:** $F_{\text{decoherence}} = \prod_{q} \exp(-t_{\text{exec}} / T_2(q))$ using `default_t2_ns = 100,000 ns` when calibration omits $T_2$.
5. **Dominant Source Reporting:** Flags `'readout'`, `'gate'`, or `'decoherence'` corresponding to $\min(F_{\text{readout}}, F_{\text{gate}}, F_{\text{decoherence}})$.

## 2. Asynchronous Schedulers

### `Scheduler` (`qos_engine/runtime/scheduler.py`)
* Protects `queue` and `completed` lists with `asyncio.Lock`.
* `_estimate_execution_time()` runs memoized longest-path DP over `qir_dag` durations when present, falling back to gate-count summation.
* **Policies:**
  * `HRRNPolicy`: $\max_j \frac{(t_{\text{now}} - t_{\text{arrival}, j}) + S_j}{S_j}$, preventing starvation of deep circuits.
  * `FormulaPolicy(c=0.5, beta=0.5)`: Anchors $\text{ref}$ to the oldest queued job and scores every candidate relative to $\text{ref}$:

    $$
    \text{Score} = c \cdot \frac{f_2 - f_1}{f_1} - (1 - c) \cdot \frac{t_2 - t_1}{t_1} + \beta \cdot \frac{u_2 - u_1}{u_1}
    $$

### `HRRNScheduler` (`qos_engine/scheduler.py`)
Powers `QosServiceServicer` (gRPC daemon), parsing OpenQASM 2.0/3.0 jobs, computing HRRN priority, running `bundle_jobs(topology)` via `qos_mp_core`, and executing `process_once()` / `run()` asynchronously.

## 3. C++17 Spatial Multi-Programmer (`qos_mp_core/bundler.cpp`)

`MultiProgrammer::bundle(pending)` packs independent Qernels onto disjoint physical regions:

1. **First-Fit Decreasing Sort:** `std::stable_sort` orders pending `QernelDescriptor`s by descending `num_qubits` to minimize chip fragmentation.
2. **Compatibility Filtering:** Pairs `(a, b)` must satisfy:
   * Capacity: `|Q_a| + |Q_b| <= |Q_hw|`
   * Score: $q_c = \alpha u_{\text{eff}} + \beta \text{ER}_b + \gamma \text{PA}_b \ge \text{compat\_threshold}$ (weights auto-normalized, default `0.4 / 0.3 / 0.3`, threshold `0.6`).
3. **Disjoint Connected Subgraph Search (`find_disjoint_placements`):**
   * Runs BFS from candidate seeds on `hw.adjacency()` to find a connected subgraph $S_a$ of size $|Q_a|$.
   * Removes $S_a$ from allowed vertices (`V \ S_a`) and runs BFS for a connected subgraph $S_b$ of size $|Q_b|$.
   * If `a` and `b` already have overlapping layouts (`layouts_overlap`), re-places `b` via `try_place_around_existing` or falls back to singleton bundles.

## 4. Circuit Partitioning & Map-Reduce `Knitter` (`qos_engine/runtime/knitter.py`)

* **`partition_cut_qernel(qernel)`:** Removes gates tagged `is_virtual_cut=True`, runs connected-component DFS over the remaining qubit interaction graph, and emits self-contained sub-Qernels with remapped local `0..k-1` qubit indices and preserved `qubit_map`.
* **`Knitter.unbundle(bundled_result, qernel_sizes)`:** Validates `len(bitstring) == sum(qernel_sizes)` and slices concatenated registers into per-Qernel histograms.
* **`Knitter.knit(sub_results, original_num_qubits)`:**
  * **Map Phase:** Converts each `KnitTask.result_counts` to probabilities across `ProcessPoolExecutor` workers (falling back to uniform $2^{-n}$ if a worker fails).
  * **Reduce Phase:** Folds partial distributions left-to-right via outer tensor product $P(ab) = P(a) \cdot P(b)$, then normalizes and prunes zero entries.
