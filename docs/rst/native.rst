Native Compiler Cores
=====================

C++17 with PyBind11
-------------------

The C++ core exports ``qos_ir_core`` and ``qos_mp_core``.

``qos_ir_core`` contains:

* ``GateType`` and ``GateNode``
* Gate dependency DAG operations
* Critical-path and entanglement metrics
* Refined qubit-interaction graphs
* Static and dynamic Qernel properties

``qos_mp_core`` contains hardware topology and multiprogramming compatibility
primitives.

Rust with PyO3
--------------

The Rust core exports ``qos_compiler_core`` and provides an original native
circuit representation with:

* Barrier removal
* Adjacent inverse-pair cancellation
* RZ rotation merging
* Linear-coupling routing
* SWAP insertion

The Rust pass is integrated as an optional optimization stage.  Python
implementations remain available when the native module cannot be loaded.

Python-native adapter
---------------------

``qos_engine.ir.native.to_native_qernel`` converts a Python Qernel dictionary
to the C++ PyBind11 representation when ``qos_ir_core`` is installed.
