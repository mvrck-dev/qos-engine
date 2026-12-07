# Runtime Kernel: Estimator, Scheduler, Bundler & Knitter

## Analytic Fidelity Estimator (`qos_engine.runtime.estimator`)

Before scheduling, `Estimator.estimate(qernel_data, calibration, layout)` predicts execution fidelity from static calibration data:

$$
F_{\text{total}} = \text{clamp}\!\left(F_{\text{readout}} \cdot F_{\text{gate}} \cdot F_{\text{decoherence}},\ 0,\ 1\right)
$$

* $F_{\text{readout}} = \prod_{i \in \text{qubits}} (1 - \varepsilon_{\text{readout}, i})$
* $F_{\text{gate}} = \prod_{g \in \text{gates}} (1 - \varepsilon_{\text{gate}, g})$
* $F_{\text{decoherence}} = \prod_{i \in \text{qubits}} \exp(-t_{\text{exec}} / T_{2, i})$

`estimate_across_backends(qernel_data, backends)` ranks all candidate QPUs best-first.

## Asynchronous Schedulers

### `qos_engine.runtime.scheduler.Scheduler`

Protects concurrent job submission and dispatch with `asyncio.Lock` across two policies:

* **`HRRNPolicy`:** Selects highest response ratio $R = \frac{W + S}{S}$ where $W$ is wait time and $S$ is estimated execution time (`qir_dag` critical-path sum or gate-count fallback).
* **`FormulaPolicy` (Paper Eq. 1):** Evaluates candidate jobs relative to the longest-waiting baseline:

$$
\text{Score} = c \cdot \frac{f_2 - f_1}{f_1} - (1 - c) \cdot \frac{t_2 - t_1}{t_1} + \beta \cdot \frac{u_2 - u_1}{u_1}
$$

### `qos_engine.scheduler.HRRNScheduler`

Powers the gRPC daemon (`QosServiceServicer`), parsing OpenQASM 2.0/3.0 jobs, running `bundle_jobs(topology)` via C++17 `qos_mp_core`, and processing jobs asynchronously.

## C++17 Spatial Multi-Programmer (`qos_mp_core`)

Implemented in `qos_engine/runtime/multi_programmer/core_cpp/bundler.cpp`:

$$
q_c = \alpha \cdot u_{\text{eff}} + \beta \cdot \text{ER}_b + \gamma \cdot \text{PA}_b, \qquad u_{\text{eff}} = \frac{|Q_a| + |Q_b|}{|Q_{\text{hw}}|}
$$

Compatible Qernels ($q_c \ge 0.6$) are assigned to **disjoint connected subgraphs** found via BFS over `HardwareTopology.coupling_map`.

## Result Recombination (`qos_engine.runtime.knitter`)

* **`Knitter.unbundle(bundled_result, qernel_sizes)`:** Slices concatenated multi-programmed measurement bitstrings back into per-Qernel count dictionaries.
* **`partition_cut_qernel(qernel)`:** Splits virtually cut circuits into independent connected-component sub-Qernels.
* **`Knitter.knit(sub_results, original_num_qubits)`:** Parallel `ProcessPoolExecutor` probability conversion (Map) followed by tensor-product reconstruction $P(ab) = P(a) \cdot P(b)$ (Reduce).
