Installation
============

Requirements
------------

* Python 3.9 or newer
* A C++17 compiler and PyBind11-compatible build environment
* Rust and Cargo for the optional native Rust compiler core

Python package
--------------

Install a released package:

.. code-block:: console

   python -m pip install qos-engine

Install directly from a source checkout:

.. code-block:: console

   python -m pip install -e ".[dev]"

Native C++ extensions are built by the standard setuptools build.  The Rust core
is compiled by the setup extension when Cargo is available.

Source build
------------

.. code-block:: console

   python -m pip install build
   python -m build

The resulting artifacts are written to ``dist/``.
