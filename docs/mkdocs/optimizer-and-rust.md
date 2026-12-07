# Middle-End Optimizer & Rust Compiler Core

## 4-Stage `OptimizerPipeline`

Defined in `qos_engine/optimizer/passes.py`, `Optimizer` (`OptimizerPipeline`) transforms a deep copy of the analyzed Qernel across four deterministic passes:

1. **`GateCancellationPass` (Python DAG):** Removes immediately adjacent DAG pairs on identical qubit tuples for self-inverses (`H`, `X`, `Y`, `Z`, `CX`, `CY`, `CZ`, `SWAP`) and adjoint pairs (`S`/`S_DG`/`SDG`, `T`/`T_DG`/`TDG`), rewiring predecessor-to-successor dependency edges.
2. **`NativeRustOptimizationPass` (Rust `qos_compiler_core`):** Marshals the Qernel into a native Rust `NativeCircuit`, executes barrier removal, disjoint-wire commuting inverse cancellation, and `RZ` angle merging, then reconstructs Qernel gates and dependencies.
3. **`FrozenQubitsPass`:** Inspects `refined_qir_edges` and freezes up to `max(1, budget // 2)` hotspot qubits whose interaction degree exceeds `degree_threshold=4`.
4. **`CircuitCutterPass`:** Identifies weight-1 edges in `refined_qir_edges` up to `optimization_budget`, tagging matching 2-qubit gates with `is_virtual_cut=True` for `partition_cut_qernel()` and `Knitter.knit()`.

## Rust `qos_compiler_core` Internals

Implemented in `native/rust/src/lib.rs` with `PyO3`:

### Disjoint-Wire Commutation

Both `cancel_adjacent_inverse_pairs()` and `merge_rz()` scan forward past intervening gates $k \in (i+1)..j$ whenever $k$ shares **no qubits** with gate $i$, stopping immediately if any intervening gate overlaps a qubit of gate $i$.

```python
import qos_compiler_core

c = qos_compiler_core.NativeCircuit(2)
c.add_gate("h", [0])
c.add_gate("s", [1])       # Disjoint qubit: H commutes past S
c.add_gate("h", [0])
assert c.cancel_adjacent_inverse_pairs() == 2
```

### Routing Algorithms: `route_linear` & `route_lookahead`

* **`route_linear(coupling_edges)`:** Inserts minimum BFS shortest-path `SWAP` chains per non-adjacent two-qubit gate and remaps both two-qubit and subsequent single-qubit gates through `layout`. Raises `RuntimeError` if a coupling graph is disconnected.
* **`route_lookahead(coupling_edges, lookahead_depth=5)`:** Precomputes all-pairs BFS shortest distances and scores adjacent candidate `SWAP`s by current gate distance plus exponentially decayed future distances over the next `lookahead_depth` two-qubit gates.
