"""
qos_engine.virtualizer.hal
~~~~~~~~~~~~~~~~~~~~~~~~~~

Abstract Hardware Abstraction Layer (HAL) for the QOS Engine Virtualizer.

This is the **only** layer in the system that is permitted to know about
vendor-specific hardware details.  Every concrete backend (IBM, IonQ, …)
must subclass :class:`QuantumBackend` and implement all abstract methods.
The rest of the engine interacts exclusively with the types defined here.

Architecture note
-----------------
::

    Logical Circuit  ──►  Virtualizer  ──►  PhysicalCircuit  ──►  QPU
                              │
                         QuantumBackend  (HAL boundary)
                              │
                   ┌──────────┴──────────┐
               IBMBackend          IonQBackend  …

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Data-classes
# ---------------------------------------------------------------------------


@dataclass
class CouplingMap:
    """Vendor-neutral representation of physical qubit connectivity.

    The map is stored as a directed adjacency list so that both directed
    (e.g. heavy-hex) and undirected (e.g. all-to-all) topologies can be
    captured uniformly.

    Parameters
    ----------
    _edges:
        List of directed ``(control, target)`` qubit-index pairs that are
        physically connected.  Populated via :meth:`from_edges`.
    _num_qubits:
        Total number of physical qubits on the device.

    Examples
    --------
    >>> cm = CouplingMap.from_edges([(0,1),(1,0),(1,2),(2,1)], num_qubits=3)
    >>> cm.get_neighbors(1)
    [0, 2]
    """

    _edges: List[Tuple[int, int]] = field(default_factory=list, repr=False)
    _num_qubits: int = 0

    # ------------------------------------------------------------------
    # Alternative constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_edges(
        cls,
        edges: List[Tuple[int, int]],
        num_qubits: int,
    ) -> "CouplingMap":
        """Construct a :class:`CouplingMap` from an edge list.

        Parameters
        ----------
        edges:
            Directed adjacency list of ``(source, target)`` pairs.
        num_qubits:
            Total number of physical qubits (may be larger than the set of
            indices appearing in *edges*, e.g. isolated ancillas).

        Returns
        -------
        CouplingMap
        """
        instance = cls(_edges=list(edges), _num_qubits=num_qubits)
        return instance

    @classmethod
    def fully_connected(cls, num_qubits: int) -> "CouplingMap":
        """Build an all-to-all coupling map for *num_qubits* qubits.

        Suitable for trapped-ion platforms where every qubit can
        interact with every other qubit.

        Parameters
        ----------
        num_qubits:
            Number of physical qubits.

        Returns
        -------
        CouplingMap
            Fully connected directed graph with ``num_qubits*(num_qubits-1)``
            directed edges.
        """
        edges: List[Tuple[int, int]] = [
            (i, j)
            for i in range(num_qubits)
            for j in range(num_qubits)
            if i != j
        ]
        return cls(_edges=edges, _num_qubits=num_qubits)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_edges(self) -> List[Tuple[int, int]]:
        """Return the complete directed edge list.

        Returns
        -------
        List[Tuple[int, int]]
            Each element is a ``(source_qubit, target_qubit)`` pair.
        """
        return list(self._edges)

    def get_neighbors(self, qubit: int) -> List[int]:
        """Return the set of qubits reachable from *qubit* in one hop.

        Parameters
        ----------
        qubit:
            Physical qubit index (0-based).

        Returns
        -------
        List[int]
            Sorted list of neighboring qubit indices.

        Raises
        ------
        ValueError
            If *qubit* is out of range for this coupling map.
        """
        if qubit < 0 or qubit >= self._num_qubits:
            raise ValueError(
                f"Qubit index {qubit} is out of range [0, {self._num_qubits})."
            )
        return sorted({t for (s, t) in self._edges if s == qubit})

    def is_connected(self, q1: int, q2: int) -> bool:
        """Return ``True`` if there is a directed edge from *q1* to *q2*.

        Parameters
        ----------
        q1:
            Source qubit index.
        q2:
            Target qubit index.

        Returns
        -------
        bool
        """
        return (q1, q2) in self._edges

    def num_qubits(self) -> int:
        """Return the total number of physical qubits.

        Returns
        -------
        int
        """
        return self._num_qubits


# ---------------------------------------------------------------------------


@dataclass
class CalibrationData:
    """Per-device calibration snapshot.

    All list-valued fields are indexed by physical qubit number.
    Gate durations are stored in nanoseconds; coherence times in
    microseconds — following IBM's convention of reporting T1/T2 in μs.

    Parameters
    ----------
    readout_errors:
        Per-qubit readout (SPAM) error probability, e.g. ``[0.03, 0.04, …]``.
    gate_errors:
        Average 2-qubit gate error probability per qubit (averaged over all
        2-qubit gates that involve that qubit).
    t1_times_us:
        Per-qubit longitudinal relaxation time T1 in microseconds.
    t2_times_us:
        Per-qubit transverse relaxation time T2 in microseconds.
    gate_durations_ns:
        Mapping of ``gate_name`` → wall-clock duration in nanoseconds.
        For multi-qubit gates the name should encode qubits, e.g.
        ``"cx_0_1"``.
    last_calibrated:
        ISO-8601 timestamp of the most recent calibration run,
        e.g. ``"2024-05-27T15:27:23-03:00"``.
    """

    readout_errors: List[float]
    gate_errors: List[float]
    t1_times_us: List[float]
    t2_times_us: List[float]
    gate_durations_ns: Dict[str, float]
    last_calibrated: str


# ---------------------------------------------------------------------------


@dataclass
class PhysicalCircuit:
    """Vendor-neutral representation of a compiled physical circuit.

    This dataclass is the *output* of the :class:`Virtualizer` stage and
    the *input* to the QPU execution layer.  It deliberately avoids any
    Qiskit or vendor SDK types so that higher-level engine layers remain
    backend-agnostic.

    Parameters
    ----------
    num_physical_qubits:
        Number of physical qubits allocated on the device.
    instructions:
        Ordered list of gate instructions in the form
        ``[{"gate": str, "qubits": List[int], "params": List[float]}, …]``.
    logical_to_physical:
        Qubit mapping produced by the transpiler:
        ``logical_qubit_index → physical_qubit_index``.
    backend_name:
        Human-readable name of the target backend, e.g. ``"fake_manila"``.
    depth:
        Critical-path depth of the transpiled circuit.
    swap_count:
        Number of SWAP gates injected by the routing pass.  Zero for
        all-to-all topologies.
    metadata:
        Optional free-form metadata dict for downstream stages
        (e.g. estimated fidelity, original circuit hash).
    """

    num_physical_qubits: int
    instructions: List[Dict[str, Any]]
    logical_to_physical: Dict[int, int]
    backend_name: str
    depth: int
    swap_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class QuantumBackend(ABC):
    """Abstract base class for all QOS hardware backends.

    Concrete subclasses encapsulate every vendor-specific API call.
    The engine always interacts with :class:`QuantumBackend` exclusively;
    it never imports Qiskit, Cirq, or any vendor SDK directly.

    Connectivity types returned by :meth:`get_connectivity_type`
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    ``'linear'``      — Nearest-neighbour chain (e.g. small IBM Eagle chips).
    ``'grid'``        — 2-D rectangular grid.
    ``'heavy-hex'``   — IBM heavy-hex lattice (Eagle, Heron, …).
    ``'all-to-all'``  — Every qubit connected to every other (trapped ions).
    ``'custom'``      — Irregular graph; inspect :meth:`get_coupling_map`.
    """

    # ------------------------------------------------------------------
    # Device introspection
    # ------------------------------------------------------------------

    @abstractmethod
    def get_coupling_map(self) -> CouplingMap:
        """Return the physical qubit connectivity graph.

        Returns
        -------
        CouplingMap
            Directed adjacency representation of physical connections.
        """

    @abstractmethod
    def get_calibration_data(self) -> CalibrationData:
        """Return the latest calibration snapshot for this device.

        Returns
        -------
        CalibrationData
            Per-qubit errors, coherence times, and gate durations.
        """

    @abstractmethod
    def get_num_qubits(self) -> int:
        """Return the total number of physical qubits on the device.

        Returns
        -------
        int
        """

    @abstractmethod
    def get_backend_name(self) -> str:
        """Return the canonical name of this backend.

        Returns
        -------
        str
            E.g. ``"fake_manila"``, ``"ionq_aria_1"``.
        """

    @abstractmethod
    def get_connectivity_type(self) -> str:
        """Return a string token describing the qubit connectivity topology.

        Returns
        -------
        str
            One of ``'linear'``, ``'grid'``, ``'heavy-hex'``,
            ``'all-to-all'``, ``'custom'``.
        """

    # ------------------------------------------------------------------
    # Compilation & execution
    # ------------------------------------------------------------------

    @abstractmethod
    def transpile(
        self,
        logical_circuit: Any,
        optimization_level: int = 2,
    ) -> PhysicalCircuit:
        """Compile *logical_circuit* to a :class:`PhysicalCircuit`.

        Parameters
        ----------
        logical_circuit:
            A logical (pre-routing) quantum circuit in whatever format the
            concrete backend accepts (e.g. :class:`qiskit.QuantumCircuit`).
        optimization_level:
            Integer in ``[0, 3]``; higher values trade compile time for
            better fidelity.  Semantics mirror Qiskit's preset pass manager
            levels.

        Returns
        -------
        PhysicalCircuit
            Vendor-neutral compiled circuit ready for execution.
        """

    @abstractmethod
    def execute(
        self,
        physical_circuit: PhysicalCircuit,
        shots: int = 1024,
    ) -> Dict[str, int]:
        """Submit *physical_circuit* to the QPU and collect measurement counts.

        Parameters
        ----------
        physical_circuit:
            Compiled circuit produced by :meth:`transpile`.
        shots:
            Number of repeated executions (shots) to perform.

        Returns
        -------
        Dict[str, int]
            Mapping of bitstring outcome (e.g. ``"0110"``) to observed count.

        Raises
        ------
        NotImplementedError
            If the backend does not support direct execution (e.g. a stub).
        RuntimeError
            If execution fails due to hardware or connectivity issues.
        """
