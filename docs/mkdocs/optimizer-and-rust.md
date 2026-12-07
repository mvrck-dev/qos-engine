# Middle-End Optimizer & Rust `qos_compiler_core` Internals

Implemented across `qos_engine/optimizer/passes.py`, `qos_engine/optimizer/native_passes.py`, and `native/rust/src/lib.rs`.

## 1. 4-Stage `OptimizerPipeline` Execution Model

Each pass receives a deep copy of the Qernel dictionary (isolating mutations) and returns the transformed Qernel. Exceptions in optional passes are caught and logged so the pipeline degrades gracefully:

```text
Analyzed Qernel
   ├──▶ 1. GateCancellationPass        (Python DAG fixed-point cancellation)
   ├──▶ 2. NativeRustOptimizationPass  (Rust PyO3 wire-commuting passes; skipped if unbuilt)
   ├──▶ 3. FrozenQubitsPass            (Prunes hotspot qubits > degree_threshold)
   └──▶ 4. CircuitCutterPass           (Flags weight-1 bridge gates with is_virtual_cut=True)
```

### `GateCancellationPass` (DAG Fixed-Point Elimination)
1. Builds `successors` and `predecessors` adjacency lists from `dependencies`.
2. Iteratively scans until `changed == False`. A gate pair `(gid, succ_id)` cancels if:
   * Both touch the exact same sorted qubit tuple,
   * Both form a self-inverse (`H`, `X`, `Y`, `Z`, `CX`, `CY`, `CZ`, `SWAP`) or an adjoint pair (`S`/`S_DG`/`SDG`, `T`/`T_DG`/`TDG`), **and**
   * `succ_preds == [gid]` (no intervening dependency on shared qubits).
3. Rewires every predecessor of `gid` directly to every successor of `succ_id` before filtering cancelled IDs out.

### `FrozenQubitsPass`, `CircuitCutterPass` & Advanced `deep_optimize=True` Passes
* **`FrozenQubitsPass(degree_threshold=4, budget=...)`:** Computes each qubit's weighted degree from `refined_qir_edges`, selects up to `budget` qubits strictly exceeding `degree_threshold`, removes all gates touching those qubits, and records `frozen_qubits`.
* **`CircuitCutterPass(budget=2)`:** Scans `refined_qir_edges` for `weight == 1`, locates the corresponding 2-qubit gate, tags `gate["is_virtual_cut"] = True`, and records `cut_gate_ids` and `num_cuts`. Downstream `partition_cut_qernel()` uses these flags to decompose the circuit into independent connected-component sub-Qernels.
* **`OneQubitFusionPass` (`qos_engine/optimizer/advanced_passes.py`):** Contracts arbitrary adjacent runs of 1-qubit gates (`H, X, Y, Z, S, T, RX, RY, RZ`) on each wire into minimal $SU(2)$ ZYZ Euler sequences (`RZ -> RY -> RZ`). Activated automatically with `QOSEngine().compile(..., deep_optimize=True)`.
* **`CommutativeCXCancellationPass`:** Eliminates redundant `CX` pairs even when separated by commuting single-qubit gates (`Z, S, SDG, T, TDG, RZ` on control; `X` on target) or disjoint wires.
* **`DeadQubitEliminationPass`:** Remaps sparse active qubit allocations down to dense indices `0..k-1` and emits `qubit_compaction_map`. See [Tutorial: Custom Compiler Passes & ZYZ Fusion](tutorials/custom-passes-and-routing.md).

## 2. Rust `NativeCircuit` Internals (`qos_compiler_core`)

### Wire-Commuting Peephole Optimization
Unlike naive peephole optimizers that only inspect consecutive vector entries `i` and `i + 1`, `NativeCircuit` implements **qubit-wire commutation**:

* **`cancel_adjacent_inverse_pairs()`:** For gate `i`, scans forward `j = i+1 .. n-1`:
  * If `gates[j].qubits == gates[i].qubits` and `gates_cancel(gates[i], gates[j])` (`|theta_a + theta_b| < 1e-12` for `RX`/`RY`/`RZ`, or inverse/adjoint pair), removes `j` and `i` and restarts fixed-point pass.
  * If `shares_qubit(gates[i].qubits, gates[j].qubits)` is true (non-cancelling gate overlaps a wire), **breaks immediately** to preserve operator ordering.
* **`merge_rz()`:** Uses the identical disjoint-wire commutation barrier to fold consecutive same-qubit `RZ` rotations past unrelated gates on other qubits (`theta = theta_1 + theta_2`).

### Hardware Routing Logic: `route_linear` vs. `route_lookahead`

#### `route_linear(coupling_edges)`
1. Maintains a mutable logical-to-physical permutation vector `layout[logical_q] = physical_q` (initialized to identity `0..n-1`).
2. Single-qubit gates map through `layout[*q]`.
3. When a two-qubit gate `(p0, p1)` is not adjacent in `coupling_edges`, runs unweighted BFS `shortest_path(&adjacency, p0, p1)` (raising `RuntimeError` on disconnected graphs).
4. Emits physical `swap(a, b)` gates along `path.windows(2)` up to `path.len() - 2`, permuting `layout` in place via `swap_layout(&mut layout, a, b)` so all subsequent 1-qubit and 2-qubit gates follow the moved logical qubits.

#### `route_lookahead(coupling_edges, lookahead_depth=5)`
1. Precomputes an all-pairs BFS shortest-path distance matrix `dist[u][v]`.
2. While `(p0, p1)` is non-adjacent, enumerates candidate adjacent `SWAP`s touching `p0` or `p1` that **strictly decrease** `dist[p0][p1]` (guaranteeing termination).
3. Scores each candidate SWAP by combining immediate post-SWAP distance with exponentially decayed distances across the next `lookahead_depth` two-qubit gates:

$$
\text{Score}(\text{SWAP}) = d_{\text{new}}(p_0, p_1) + \sum_{k=1}^{\text{depth}} 0.5 \cdot (0.6)^{k-1} \cdot d_{\text{new}}\!\left(g_k\right)
$$

This prefers SWAPs that bring the active gate together **while simultaneously moving qubits closer for upcoming multi-qubit gates**.
