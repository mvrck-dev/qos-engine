"""IBM Quantum Runtime adapter for real hardware and explicit service backends.

No fake-provider backend is used here.  A backend is obtained from an
explicit :class:`qiskit_ibm_runtime.QiskitRuntimeService` or supplied directly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from qiskit import QuantumCircuit
from qiskit.circuit.library import (
    CXGate,
    CZGate,
    ECRGate,
    HGate,
    IGate,
    RXGate,
    RZGate,
    SdgGate,
    SGate,
    SwapGate,
    SXGate,
    TdgGate,
    TGate,
    XGate,
    YGate,
    ZGate,
)
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from qos_engine.virtualizer.hal import CouplingMap, PhysicalCircuit, QuantumBackend


class IBMRuntimeBackend(QuantumBackend):
    """QOS adapter for IBM Quantum hardware via IBM Runtime.

    Parameters
    ----------
    backend_name:
        IBM Runtime backend name, such as ``"ibm_brisbane"``.
    service:
        An existing ``QiskitRuntimeService`` instance.
    backend:
        An existing Qiskit ``BackendV2`` instance.  If supplied, ``service``
        and ``backend_name`` are optional.
    channel:
        IBM Runtime channel when creating a service, for example ``"ibm_quantum_platform"``.
    instance:
        IBM Runtime service instance or CRN, if required by the account.
    token:
        Optional IBM token.  Prefer environment variables or saved credentials.

    Raises
    ------
    RuntimeError
        If no explicit service or backend is supplied.
    """

    def __init__(
        self,
        backend_name: Optional[str] = None,
        *,
        service: Optional[QiskitRuntimeService] = None,
        backend: Optional[Any] = None,
        channel: Optional[str] = None,
        instance: Optional[str] = None,
        token: Optional[str] = None,
    ) -> None:
        if backend is None:
            if service is None:
                kwargs: Dict[str, Any] = {}
                if channel:
                    kwargs["channel"] = channel
                if instance:
                    kwargs["instance"] = instance
                if token:
                    kwargs["token"] = token
                try:
                    service = QiskitRuntimeService(**kwargs)
                except Exception as exc:
                    raise RuntimeError(
                        "A real IBM backend requires credentials or a saved IBM Runtime account"
                    ) from exc
            if not backend_name:
                raise ValueError("backend_name is required when resolving an IBM Runtime backend")
            backend = service.backend(name=backend_name, instance=instance)

        self._backend = backend
        self._backend_name = str(getattr(backend, "name", backend_name or "unknown_ibm_backend"))

    @classmethod
    def from_service(
        cls,
        service: QiskitRuntimeService,
        backend_name: str,
        instance: Optional[str] = None,
    ) -> "IBMRuntimeBackend":
        """Create an adapter from an existing IBM Runtime service."""
        return cls(backend_name, service=service, instance=instance)

    @classmethod
    def from_backend(cls, backend: Any) -> "IBMRuntimeBackend":
        """Create an adapter around an already resolved IBM BackendV2."""
        return cls(backend=backend)

    def get_backend_name(self) -> str:
        """Return the canonical IBM backend name."""
        return self._backend_name

    def get_num_qubits(self) -> int:
        """Return the backend's physical qubit count."""
        return int(getattr(self._backend, "num_qubits"))

    def get_connectivity_type(self) -> str:
        """Return a stable topology description for scheduling logic."""
        coupling = self.get_coupling_map()
        edges = coupling.get_edges()
        if not edges:
            return "all-to-all"
        undirected = {(min(a, b), max(a, b)) for a, b in edges}
        if len(undirected) == coupling.num_qubits() * (coupling.num_qubits() - 1) // 2:
            return "all-to-all"
        return "custom"

    def get_coupling_map(self) -> CouplingMap:
        """Return physical qubit connectivity from the IBM target."""
        cmap = getattr(self._backend, "coupling_map", None)
        if cmap is not None:
            try:
                edges = [(int(a), int(b)) for a, b in cmap.get_edges()]
                return CouplingMap.from_edges(edges, num_qubits=self.get_num_qubits())
            except (AttributeError, TypeError):
                pass

        target = getattr(self._backend, "target", None)
        edges = []
        if target is not None:
            for instruction in target.instructions:
                op_name = getattr(instruction, "operation_name", "")
                if op_name.lower() in {"cx", "cz", "ecr", "rxx", "rzx"}:
                    qargs = getattr(instruction, "qargs", None)
                    if qargs:
                        edges.extend((int(a), int(b)) for a, b in qargs)
        return CouplingMap.from_edges(edges, num_qubits=self.get_num_qubits())

    def get_calibration_data(self):
        """Return backend properties in the vendor-neutral calibration format."""
        from qos_engine.virtualizer.hal import CalibrationData

        properties = getattr(self._backend, "properties", None)
        if callable(properties):
            props = properties()
        else:
            props = properties

        n = self.get_num_qubits()
        readout = [0.0] * n
        t1 = [0.0] * n
        t2 = [0.0] * n
        gate_errors = [0.0] * n

        if props is not None:
            for qubit in range(n):
                try:
                    readout[qubit] = float(props.readout_error(qubit))
                except Exception:
                    pass
                try:
                    t1[qubit] = float(props.t1(qubit)) * 1e6
                    t2[qubit] = float(props.t2(qubit)) * 1e6
                except Exception:
                    pass

        gate_durations: Dict[str, float] = {}
        target = getattr(self._backend, "target", None)
        if target is not None:
            for gate_name in getattr(target, "operation_names", []):
                try:
                    duration = target.operation_from_name(gate_name).duration
                    if duration is not None:
                        gate_durations[gate_name.lower()] = float(duration) * 1e9
                except Exception:
                    pass

        last_calibrated = "unknown"
        if props is not None:
            stamp = getattr(props, "last_update_date", None)
            if hasattr(stamp, "isoformat"):
                last_calibrated = stamp.isoformat()

        return CalibrationData(
            readout_errors=readout,
            gate_errors=gate_errors,
            t1_times_us=t1,
            t2_times_us=t2,
            gate_durations_ns=gate_durations,
            last_calibrated=last_calibrated,
        )

    def transpile(self, logical_circuit: Any, optimization_level: int = 2) -> PhysicalCircuit:
        """Transpile a circuit for the real IBM target."""
        if not isinstance(logical_circuit, QuantumCircuit):
            raise TypeError("logical_circuit must be a qiskit.QuantumCircuit")
        if optimization_level not in (0, 1, 2, 3):
            raise ValueError("optimization_level must be in 0, 1, 2, or 3")

        pm = generate_preset_pass_manager(
            optimization_level=optimization_level,
            backend=self._backend,
        )
        transpiled = pm.run(logical_circuit)

        instructions = []
        for instruction in transpiled.data:
            operation = instruction.operation
            qubits = [transpiled.find_bit(q).index for q in instruction.qubits]
            instructions.append({
                "gate": str(operation.name),
                "qubits": qubits,
                "params": [float(p) for p in getattr(operation, "params", [])],
            })

        initial_layout = {}
        for index, qubit in enumerate(logical_circuit.qubits):
            initial_layout[index] = index

        return PhysicalCircuit(
            num_physical_qubits=self.get_num_qubits(),
            instructions=instructions,
            logical_to_physical=initial_layout,
            backend_name=self.get_backend_name(),
            depth=transpiled.depth(),
            swap_count=sum(1 for instruction in instructions if instruction["gate"] == "swap"),
            metadata={"basis_gates": sorted(getattr(self._backend.target, "operation_names", []))},
        )

    def execute(self, physical_circuit: PhysicalCircuit, shots: int = 1024) -> Dict[str, int]:
        """Submit a transpiled circuit to real IBM Quantum hardware."""
        if shots <= 0:
            raise ValueError("shots must be a positive integer")

        from qiskit import ClassicalRegister

        qc = QuantumCircuit(physical_circuit.num_physical_qubits)
        qc.metadata = dict(physical_circuit.metadata)
        qc.add_register(ClassicalRegister(physical_circuit.num_physical_qubits, "meas"))
        for instruction in physical_circuit.instructions:
            name = instruction["gate"].lower()
            qubits = instruction["qubits"]
            params = instruction.get("params", [])
            if name == "measure":
                for qubit in qubits:
                    qc.measure(qubit, qubit)
                continue
            if name == "reset":
                for qubit in qubits:
                    qc.reset(qubit)
                continue
            if name == "barrier":
                qc.barrier(*qubits)
                continue
            gate_map = {
                "h": HGate,
                "x": XGate,
                "y": YGate,
                "z": ZGate,
                "s": SGate,
                "sdg": SdgGate,
                "t": TGate,
                "tdg": TdgGate,
                "sx": SXGate,
                "rx": RXGate,
                "rz": RZGate,
                "cx": CXGate,
                "cz": CZGate,
                "ecr": ECRGate,
                "swap": SwapGate,
                "id": IGate,
            }
            gate_type = gate_map.get(name)
            if gate_type is not None:
                try:
                    operation = gate_type(*params) if params else gate_type()
                    qc.append(operation, qubits)
                    continue
                except Exception:
                    pass
            raise RuntimeError(f"Unsupported reconstructed IBM instruction '{name}'")

        sampler = SamplerV2(mode=self._backend)
        job = sampler.run([qc], shots=shots)
        result = job.result()

        counts: Dict[str, int] = {}
        for pub_result in result:
            data = getattr(pub_result, "data", pub_result)
            meas = getattr(data, "meas", None)
            if meas is not None and hasattr(meas, "get_counts"):
                for bitstring, count in meas.get_counts().items():
                    counts[bitstring] = counts.get(bitstring, 0) + int(count)
                continue
            for register_name in getattr(data, "__dict__", {}).values():
                if hasattr(register_name, "get_counts"):
                    for bitstring, count in register_name.get_counts().items():
                        counts[bitstring] = counts.get(bitstring, 0) + int(count)
        if not counts:
            raise RuntimeError("IBM Sampler result contained no classical measurement counts")
        return counts
