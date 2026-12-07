Testing and Validation
======================

Run the project-owned suite:

.. code-block:: console

   python -m pytest -q tests

Native tests cover:

* C++ PyBind11 QIR construction and metrics
* C++ multiprogramming topology construction
* Rust inverse-pair cancellation
* Rust linear routing
* Conversion between Python dictionaries and native Qernels

Build validation
----------------

.. code-block:: console

   python setup.py build_ext --inplace
   python -m build

Package validation should include installing the built wheel into a clean
virtual environment, importing all public modules, and running the smoke tests
without relying on files left in the source checkout.
