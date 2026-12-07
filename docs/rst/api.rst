Public API
==========

Top-level package
-----------------

.. autoclass:: qos_engine.main.QOSEngine
   :members:
   :special-members: __init__

.. autoclass:: qos_engine.main.CompilationResult
   :members:

Frontend
--------

.. autoclass:: qos_engine.frontend.adapters.openqasm_adapter.OpenQASMAdapter
   :members:

.. autoclass:: qos_engine.frontend.adapters.qiskit_adapter.QiskitAdapter
   :members:

.. autoclass:: qos_engine.frontend.analyzer.Analyzer
   :members:

Optimizer
---------

.. autoclass:: qos_engine.optimizer.passes.Optimizer
   :members:

Virtualizer HAL
---------------

.. autoclass:: qos_engine.virtualizer.hal.QuantumBackend
   :members:

.. autoclass:: qos_engine.virtualizer.hal.CouplingMap
   :members:

.. autoclass:: qos_engine.virtualizer.hal.CalibrationData
   :members:

.. autoclass:: qos_engine.virtualizer.hal.PhysicalCircuit
   :members:

Runtime
-------

.. autoclass:: qos_engine.runtime.estimator.Estimator
   :members:

.. autoclass:: qos_engine.runtime.scheduler.Scheduler
   :members:

.. autoclass:: qos_engine.runtime.knitter.Knitter
   :members:
