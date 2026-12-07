QOS Engine — Complete Technical Documentation
================================================

Version 0.1.0

.. include:: architecture.rst

.. include:: installation.rst

.. include:: usage.rst

Public API Reference
====================

Top-level Package
-----------------

``qos_engine.QOSEngine``
   Primary compilation and execution entry point.

``qos_engine.CompilationResult``
   Structured compilation and execution result containing the Qernel, physical
   circuit, fidelity estimate, and execution metadata.

Compiler Frontend
-----------------

``qos_engine.frontend.adapters.openqasm_adapter.OpenQASMAdapter``
   Parses OpenQASM 2.0 or 3.0 source and converts it to the canonical Qernel
   dictionary format.

``qos_engine.frontend.adapters.qiskit_adapter.QiskitAdapter``
   Converts a Qiskit ``QuantumCircuit`` into the canonical Qernel dictionary.

``qos_engine.frontend.analyzer.Analyzer``
   Runs frontend analysis passes and enriches Qernel data.

Optimizer
---------

``qos_engine.optimizer.passes.Optimizer``
   Runs the middle-end optimization pass pipeline.

Virtualizer
-----------

``qos_engine.virtualizer.hal.QuantumBackend``
   Abstract hardware interface for transpilation and execution.

``qos_engine.virtualizer.hal.CouplingMap``
   Vendor-neutral directed physical-coupling representation.

``qos_engine.virtualizer.hal.CalibrationData``
   Vendor-neutral readout, gate, coherence, and duration calibration data.

``qos_engine.virtualizer.hal.PhysicalCircuit``
   Vendor-neutral transpiled circuit ready for backend execution.

Runtime
-------

``qos_engine.runtime.estimator.Estimator``
   Estimates fidelity from calibration and logical-to-physical layout data.

``qos_engine.runtime.scheduler.Scheduler``
   Maintains and dispatches scheduled jobs according to a scheduling policy.

``qos_engine.runtime.knitter.Knitter``
   Unbundles multiplexed results and recombines circuit-cut partial results.

Native Integration
------------------

``qos_engine.ir.native.to_native_qernel``
   Converts a Python Qernel dictionary to the C++ PyBind11 representation when
   ``qos_ir_core`` is available.

``qos_compiler_core.NativeCircuit``
   Original Rust/PyO3 native circuit used for compiler rewrites and routing.

.. include:: native.rst

.. include:: testing.rst

.. include:: lifecycle.rst
