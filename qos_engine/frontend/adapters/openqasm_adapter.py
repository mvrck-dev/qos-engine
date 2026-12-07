"""
qos_engine/frontend/adapters/openqasm_adapter.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Converts raw OpenQASM 2.0 / 3.0 strings (or files) into the vendor-neutral
Qernel dict format without coupling the rest of the QOS engine to Qiskit.

Design rationale
----------------
Parsing QASM is a hard, solved problem – Qiskit does it well.  Rather than
re-implementing a grammar we delegate *only* the parsing step to Qiskit and
then hand the resulting :class:`~qiskit.QuantumCircuit` to
:class:`~qos_engine.frontend.adapters.qiskit_adapter.QiskitAdapter`.  Every
component above the Frontend remains vendor-neutral.

Supported dialects
------------------
* **OpenQASM 2.0** – parsed via ``qiskit.qasm2.loads`` / ``load``.
* **OpenQASM 3.0** – parsed via ``qiskit.qasm3.loads`` / ``load`` when the
  ``qiskit-qasm3-import`` optional dependency is present; falls back to
  QASM 2 parsing with a logged warning otherwise.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from qiskit import QuantumCircuit

from qos_engine.frontend.adapters.qiskit_adapter import QiskitAdapter

logger = logging.getLogger(__name__)


class OpenQASMAdapter:
    """Convert OpenQASM 2.0 / 3.0 source to a Qernel dict.

    Qiskit is used *only* as a parser backend.  The resulting
    :class:`~qiskit.QuantumCircuit` is immediately handed to
    :class:`~qos_engine.frontend.adapters.qiskit_adapter.QiskitAdapter` for
    translation into the engine-internal format.

    Parameters
    ----------
    strict_qasm3:
        When ``True``, raise :exc:`ImportError` if the QASM 3 parser is
        unavailable instead of silently falling back to QASM 2.  Defaults to
        ``False``.
    """

    def __init__(self, *, strict_qasm3: bool = False) -> None:
        self._qiskit_adapter = QiskitAdapter()
        self._strict_qasm3 = strict_qasm3

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def convert(self, qasm_string: str) -> Dict[str, Any]:
        """Parse *qasm_string* and return a Qernel dict.

        The dialect (QASM 2 or 3) is auto-detected from the first non-blank
        line: strings starting with ``OPENQASM 3`` are treated as QASM 3,
        everything else as QASM 2.

        Parameters
        ----------
        qasm_string:
            Raw QASM source code as a Python string.

        Returns
        -------
        dict
            Qernel intermediate representation dict (see
            :mod:`qos_engine.frontend.adapters.qiskit_adapter`).

        Raises
        ------
        ValueError
            If *qasm_string* cannot be parsed by either dialect parser.
        """
        if not self.validate_qasm(qasm_string):
            raise ValueError(
                "OpenQASMAdapter: the provided string does not appear to be "
                "valid QASM (missing 'OPENQASM' version header)."
            )
        circuit = self._parse_string(qasm_string)
        return self._qiskit_adapter.convert(circuit)

    def convert_file(self, filepath: str) -> Dict[str, Any]:
        """Read *filepath* from disk and convert its QASM content.

        Parameters
        ----------
        filepath:
            Absolute or relative path to a ``.qasm`` file.

        Returns
        -------
        dict
            Qernel intermediate representation dict.

        Raises
        ------
        FileNotFoundError
            If *filepath* does not exist.
        ValueError
            If the file content cannot be parsed.
        """
        if not os.path.isfile(filepath):
            raise FileNotFoundError(
                f"OpenQASMAdapter: no such file: '{filepath}'"
            )
        with open(filepath, "r", encoding="utf-8") as fh:
            qasm_string = fh.read()
        return self.convert(qasm_string)

    def validate_qasm(self, qasm_string: str) -> bool:
        """Perform a lightweight structural validation of *qasm_string*.

        This is intentionally cheap: it only checks that the string contains
        an ``OPENQASM`` version header.  Full parse errors will surface when
        :meth:`convert` is called.

        Parameters
        ----------
        qasm_string:
            QASM source to validate.

        Returns
        -------
        bool
            ``True`` if the string looks structurally valid, ``False``
            otherwise.
        """
        for line in qasm_string.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("//"):
                return stripped.upper().startswith("OPENQASM")
        return False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_qasm3(self, qasm_string: str) -> bool:
        """Return ``True`` if *qasm_string* declares OpenQASM version ≥ 3."""
        for line in qasm_string.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("//"):
                return stripped.upper().startswith("OPENQASM 3")
        return False

    def _parse_string(self, qasm_string: str) -> QuantumCircuit:
        """Dispatch to the correct Qiskit parser and return a QuantumCircuit.

        Parameters
        ----------
        qasm_string:
            Validated QASM source.

        Returns
        -------
        QuantumCircuit
        """
        if self._is_qasm3(qasm_string):
            return self._parse_qasm3_string(qasm_string)
        return self._parse_qasm2_string(qasm_string)

    @staticmethod
    def _parse_qasm2_string(qasm_string: str) -> QuantumCircuit:
        """Parse an OpenQASM 2.0 string using ``qiskit.qasm2``."""
        try:
            from qiskit import qasm2  # type: ignore[import]

            return qasm2.loads(qasm_string)
        except Exception as exc:  # pragma: no cover
            raise ValueError(
                f"OpenQASMAdapter: QASM 2 parse error: {exc}"
            ) from exc

    def _parse_qasm3_string(self, qasm_string: str) -> QuantumCircuit:
        """Parse an OpenQASM 3.0 string using ``qiskit.qasm3``.

        Falls back to the QASM 2 parser if ``qiskit-qasm3-import`` is not
        installed and :attr:`strict_qasm3` is ``False``.
        """
        try:
            from qiskit import qasm3  # type: ignore[import]

            return qasm3.loads(qasm_string)
        except ImportError:
            if self._strict_qasm3:
                raise
            logger.warning(
                "OpenQASMAdapter: 'qiskit-qasm3-import' not available; "
                "falling back to QASM 2 parser.  Install it with: "
                "pip install qiskit-qasm3-import"
            )
            return self._parse_qasm2_string(qasm_string)
        except Exception as exc:  # pragma: no cover
            raise ValueError(
                f"OpenQASMAdapter: QASM 3 parse error: {exc}"
            ) from exc
