"""OpenQASM parsing compatibility utilities.

The parser produces profile information for legacy scheduler integrations.
Canonical frontend conversion is provided by the adapter modules.
"""

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag


class QASMParser:
    """Parse OpenQASM source and provide a small legacy circuit profile."""

    def __init__(self, qasm_string: str):
        """Initialize the parser from an OpenQASM source string.

        Parameters
        ----------
        qasm_string:
            OpenQASM 2.0 source text.

        Raises
        ------
        ValueError
            If Qiskit cannot parse the source.
        """
        self.qasm_string = qasm_string
        try:
            self.circuit = QuantumCircuit.from_qasm_str(qasm_string)
        except Exception as exc:
            raise ValueError(f"Invalid OpenQASM: {exc}") from exc
        self.dag = circuit_to_dag(self.circuit)

    def profile(self):
        """Return basic qubit, depth, gate-count, and total-gate metrics."""
        return {
            "num_qubits": self.circuit.num_qubits,
            "depth": self.circuit.depth(),
            "gate_count": dict(self.circuit.count_ops()),
            "total_gates": sum(self.circuit.count_ops().values()),
        }
