# Native C++17 & Rust FFI Internals

QOS splits performance-critical graph traversals, bin-packing heuristics, and wire-commuting peephole transformations out of interpreted Python into compiled native extensions while maintaining graceful Python fallbacks when extensions are not built.

```mermaid
flowchart LR
    Py["Python Kernel & Adapters"] -->|"PyBind11 (qir_core.cpp)"| CppIR["qos_ir_core (.so)"]
    Py -->|"PyBind11 (bundler.cpp)"| CppMP["qos_mp_core (.so)"]
    Py -->|"PyO3 (lib.rs)"| RustOpt["qos_compiler_core (.so)"]
```

---

## 1. Extension Inventory & Build Toolchain

| Module | Source | Binding Layer | Build Driver | Fallback Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `qos_ir_core` | `qos_engine/ir/core_cpp/qir_core.cpp` | PyBind11 (`-std=c++17`) | `setuptools` (`setup.py`) | Python Qernel dict ops only |
| `qos_mp_core` | `qos_engine/runtime/multi_programmer/core_cpp/bundler.cpp` | PyBind11 (`-std=c++17`) | `setuptools` (`setup.py`) | 1-job-per-bundle fallback in scheduler |
| `qos_compiler_core` | `native/rust/src/lib.rs` | PyO3 0.23 (`cdylib`) | `maturin` (`native/rust/Cargo.toml`) | Pure-Python `OptimizerPipeline` passes |

### Rebuilding Extensions After Code Edits

```bash
source venv/bin/activate

# 1. Build C++17 PyBind11 extensions in-place
python setup.py build_ext --inplace

# 2. Build Rust PyO3 extension into the active venv
maturin develop -m native/rust/Cargo.toml --release

# 3. Verify loaded native symbols
qos-cli doctor
```

---

## 2. C++17 IR Core (`qir_core.cpp`)

### Integer Gate Encoding (`GateType`)

Rather than heap-allocating gate strings per node in tight DAG loops, `qos_ir_core` maps gate names onto a compact `enum class GateType` (`0..18`: `I`, `X`, `Y`, `Z`, `H`, `S`, `SDG`, `T`, `TDG`, `RX`, `RY`, `RZ`, `CX`, `CY`, `CZ`, `SWAP`, `CCX`, `MEASURE`, `RESET`, `BARRIER`, `CUSTOM`).

### Data Structures & Memory Ownership

* `QIR` stores gates in a flat `std::vector<Gate>` indexed by monotonic `gate_id`, paired with `adjacency_list_` and `reverse_adjacency_list_` maps.
* **Cycle Guard on `add_dependency(u, v)`:** Before inserting a directed edge `u -> v`, C++ runs a bounded BFS starting from `v` over `adjacency_list_` checking whether `u` is already reachable. If reachable, it throws `std::invalid_argument`, propagating as `ValueError` in Python before mutating state.
* **Longest Path & Topological DP:**
  * `get_layers()` executes Kahn's BFS topological sort over in-degrees, grouping gates into simultaneous parallel layers.
  * `get_critical_path()` computes longest DAG chains via dynamic programming in $\mathcal{O}(V + E)$.
  * Forward and backward pass distances identify slack-zero critical gates and candidate non-local `RefinedQIR` cut edges (`CCX` decomposes into 3 logical 2-qubit entanglement boundaries).

---

## 3. C++17 Spatial Multi-Programmer (`bundler.cpp`)

The multi-programmer packs small independent jobs side-by-side onto disjoint subgraphs of a single calibration topology.

### Canonical Subgraph Enumeration

`HardwareTopology::get_connected_subgraphs(size_t size)` avoids duplicate subgraph permutations by enforcing a canonical seed constraint: BFS expansion from vertex $s$ only traverses neighbors $v$ with $v > s$. This guarantees each connected induced $k$-vertex subgraph is emitted once without maintaining a global power-set hash table.

### Multi-Factor Compatibility Metric

`CompatibilityScorer` scores any pair of candidate workloads $(A, B)$ using weighted structural similarity and normalized conflict overlap:

$$
S(A, B) = \alpha \cdot s_{\text{entanglement}}(A, B) + \beta \cdot s_{\text{depth}}(A, B) + \gamma \cdot s_{\text{parallelism}}(A, B)
$$

with default kernel weights $(\alpha, \beta, \gamma) = (0.4, 0.3, 0.3)$ and default packing threshold `compat_threshold = 0.6`.

### First-Fit Decreasing (FFD) Placement

1. Sort `QernelDescriptor` jobs by qubit demand (largest first).
2. Scan candidate compatible bundles ($\ge \text{compat\_threshold}$).
3. Attempt `try_place_around_existing()` on disjoint physical vertices using `find_disjoint_placements()`.
4. Emit grouped `List[List[str]]` job-ID bundles back to Python `HRRNScheduler.bundle_jobs()`.

---

## 4. Rust PyO3 Compiler Core (`native/rust/src/lib.rs`)

### `NativeCircuit` Representation

`NativeCircuit` mirrors canonical QOS instructions as `Vec<GateOp>` behind Python FFI (`#[pyclass]`):

* `wire_commuting_cancel()`: Iterates per-qubit wire timelines and cancels self-inverse pairs (`H-H`, `X-X`, `Y-Y`, `Z-Z`, `CX-CX`, `CZ-CZ`, `SWAP-SWAP`) across non-overlapping gates on untouched wires.
* `merge_consecutive_rz()`: Merges adjacent `RZ(\theta_1)` + `RZ(\theta_2)` on the same target qubit into `RZ(\theta_1 + \theta_2)` wrapped cleanly into $(-\pi, \pi]$, eliminating zero-angle rotations within `1e-12`.
* `route_linear(num_qubits)`: Minimal nearest-neighbor SWAP insertion baseline on a 1D chain $\{0, 1, \dots, n-1\}$.
* `route_lookahead(edges, num_qubits, lookahead_depth, decay_weight)`: Implements bounded-horizon SABRE-style heuristic SWAP routing minimizing:

$$
H(\pi, F, E) = \sum_{(u,v) \in F} d(\pi(u), \pi(v)) + w_{\text{decay}} \sum_{(u',v') \in E_{\text{lookahead}}} d(\pi(u'), \pi(v'))
$$

over candidate SWAP edges $(p, q)$ adjacent to active front-layer gates $F$.
