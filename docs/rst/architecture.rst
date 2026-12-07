Architecture
============

Pipeline
--------

The QOS compilation and execution pipeline is organized as follows:

.. code-block:: text

   SDK / OpenQASM
         |
         v
   Frontend adapters
         |
         v
   Analyzer and Qernel IR
         |
         v
   Python / Rust optimizer passes
         |
         v
   Virtualizer and backend HAL
         |
         v
   Estimator and scheduler
         |
         v
   Execution and result knitting

The Python representation is vendor-neutral.  A backend adapter is the boundary
that knows about a specific hardware SDK or simulator.

Major layers
------------

Frontend
   Converts Qiskit circuits and OpenQASM source into canonical gate dictionaries.

Analyzer
   Builds gate dependencies, hotspot information, entanglement metrics, critical
   depth, and a refined qubit-interaction graph.

Optimizer
   Applies rewrite and transformation passes, including inverse cancellation,
   RZ merging, frozen-qubit handling, and circuit-cut metadata.

Virtualizer
   Exposes a vendor-neutral hardware abstraction layer and returns a physical
   circuit containing a logical-to-physical layout.

Runtime
   Estimates fidelity, schedules jobs, multiplexes compatible programs,
   executes circuits, and recombines split or bundled results.

Native boundaries
-----------------

C++17 with PyBind11 provides native QIR and multiprogramming structures.  Rust
with PyO3 provides native compiler passes.  Native modules are acceleration
boundaries with Python fallbacks.
