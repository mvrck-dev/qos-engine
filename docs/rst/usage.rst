Usage
=====

Compile OpenQASM
----------------

.. code-block:: python

   from qos_engine import QOSEngine

   source = '''
   OPENQASM 2.0;
   include "qelib1.inc";
   qreg q[2];
   creg c[2];
   h q[0];
   cx q[0],q[1];
   measure q[0] -> c[0];
   measure q[1] -> c[1];
   '''

   engine = QOSEngine()
   qernel = engine.compile(source)

   print(qernel["num_qubits"])
   print(qernel["entanglement_ratio"])

Compile a Qiskit circuit
------------------------

.. code-block:: python

   from qiskit import QuantumCircuit
   from qos_engine import QOSEngine

   circuit = QuantumCircuit(2)
   circuit.h(0)
   circuit.cx(0, 1)

   qernel = QOSEngine().compile_circuit(circuit)

Execute on IBM Quantum hardware
-------------------------------

.. code-block:: python

   from qiskit_ibm_runtime import QiskitRuntimeService
   from qos_engine import IBMRuntimeBackend, QOSEngine

   service = QiskitRuntimeService(channel="ibm_quantum")
   backend = IBMRuntimeBackend.from_service(service, "ibm_brisbane")
   result = QOSEngine(backend).execute(source, shots=1024)

   print(result.metadata["backend"])
   print(result.metadata["counts"])

The returned ``qos_engine.main.CompilationResult`` separates the vendor-neutral
Qernel, physical circuit, fidelity estimate, and execution metadata.
