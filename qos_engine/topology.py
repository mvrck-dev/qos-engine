"""Backend-aware circuit routing helpers."""

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager


class TopologyRouter:
    """Route circuits using an explicitly supplied Qiskit backend."""

    def __init__(self, backend=None):
        if backend is None:
            raise ValueError("TopologyRouter requires an explicit backend; fake backends are not supported")
        self.backend = backend
        self.coupling_map = getattr(backend, "coupling_map", None)

    def route(self, circuit, optimization_level=3):
        """Transpile a circuit for the supplied backend."""
        if not hasattr(self.backend, "target"):
            raise ValueError("Backend does not expose a Qiskit target")
        pm = generate_preset_pass_manager(
            optimization_level=optimization_level,
            backend=self.backend,
        )
        return pm.run(circuit)
