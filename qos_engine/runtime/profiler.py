"""ASAP nanosecond hardware schedule timeline profiler and dynamical decoupling analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from qos_engine.virtualizer.hal import CalibrationData, PhysicalCircuit


@dataclass
class GateScheduleSlot:
    """Scheduled hardware execution interval for one gate instruction."""

    gate: str
    qubits: List[int]
    start_ns: float
    end_ns: float


@dataclass
class IdleWindow:
    """Idle decoherence interval between consecutive operations on a physical qubit."""

    qubit: int
    start_ns: float
    end_ns: float

    @property
    def duration_ns(self) -> float:
        return max(0.0, self.end_ns - self.start_ns)


@dataclass
class TimelineProfile:
    """Summary of ASAP physical execution timing, parallelism, and DD insertion hints."""

    critical_path_ns: float
    total_active_ns: float
    parallelism_utilization: float
    slots: List[GateScheduleSlot] = field(default_factory=list)
    idle_windows: List[IdleWindow] = field(default_factory=list)
    dd_hints: List[Dict[str, float | int | str]] = field(default_factory=list)


class QubitTimelineProfiler:
    """Compute ASAP hardware schedules and identify dynamical decoupling (XY4/CPMG) opportunities."""

    _FALLBACK_NS: Dict[str, float] = {
        "rx": 50.0,
        "ry": 50.0,
        "rz": 0.0,
        "sx": 50.0,
        "x": 50.0,
        "h": 50.0,
        "s": 50.0,
        "t": 50.0,
        "cx": 300.0,
        "cz": 300.0,
        "ecr": 350.0,
        "swap": 900.0,
        "measure": 1000.0,
        "reset": 1000.0,
        "barrier": 0.0,
    }

    def __init__(self, dd_threshold_ns: float = 400.0) -> None:
        self._dd_threshold_ns = dd_threshold_ns

    def profile(self, physical: PhysicalCircuit, calibration: CalibrationData) -> TimelineProfile:
        """Compute ASAP timing slots, idle gaps, and DD recommendations for ``physical``."""
        qubit_ready_ns: Dict[int, float] = {}
        slots: List[GateScheduleSlot] = []
        idle_windows: List[IdleWindow] = []
        active_ns = 0.0

        for instr in physical.instructions:
            g = str(instr.get("gate", "custom")).lower()
            qs = [int(q) for q in instr.get("qubits", [])]
            if not qs:
                continue

            if g == "barrier":
                sync_t = max((qubit_ready_ns.get(q, 0.0) for q in qs), default=0.0)
                for q in qs:
                    prev = qubit_ready_ns.get(q, 0.0)
                    if sync_t - prev > 1e-9:
                        idle_windows.append(IdleWindow(qubit=q, start_ns=prev, end_ns=sync_t))
                    qubit_ready_ns[q] = sync_t
                continue

            dur = self._lookup_duration_ns(g, qs, calibration)
            start_t = max((qubit_ready_ns.get(q, 0.0) for q in qs), default=0.0)
            end_t = start_t + dur

            for q in qs:
                prev = qubit_ready_ns.get(q, 0.0)
                if start_t - prev > 1e-9:
                    idle_windows.append(IdleWindow(qubit=q, start_ns=prev, end_ns=start_t))
                qubit_ready_ns[q] = end_t

            active_ns += dur * len(qs)
            slots.append(GateScheduleSlot(gate=g, qubits=qs, start_ns=start_t, end_ns=end_t))

        crit_ns = max(qubit_ready_ns.values(), default=0.0)
        # Trailing idle windows up to circuit completion
        for q, ready in sorted(qubit_ready_ns.items()):
            if crit_ns - ready > 1e-9:
                idle_windows.append(IdleWindow(qubit=q, start_ns=ready, end_ns=crit_ns))

        num_active_qubits = max(len(qubit_ready_ns), 1)
        denom = crit_ns * num_active_qubits
        utilization = min(1.0, active_ns / denom) if denom > 0.0 else 0.0

        dd_hints: List[Dict[str, float | int | str]] = []
        for win in idle_windows:
            if win.duration_ns >= self._dd_threshold_ns:
                sequence = "XY4" if win.duration_ns >= 2.0 * self._dd_threshold_ns else "CPMG"
                dd_hints.append({
                    "qubit": win.qubit,
                    "start_ns": win.start_ns,
                    "end_ns": win.end_ns,
                    "duration_ns": win.duration_ns,
                    "recommended_sequence": sequence,
                })

        return TimelineProfile(
            critical_path_ns=crit_ns,
            total_active_ns=active_ns,
            parallelism_utilization=utilization,
            slots=slots,
            idle_windows=idle_windows,
            dd_hints=dd_hints,
        )

    def _lookup_duration_ns(self, gate: str, qubits: List[int], cal: CalibrationData) -> float:
        key_specific = f"{gate}_{'_'.join(str(q) for q in qubits)}"
        if key_specific in cal.gate_durations_ns:
            return float(cal.gate_durations_ns[key_specific])
        if gate in cal.gate_durations_ns:
            return float(cal.gate_durations_ns[gate])
        return self._FALLBACK_NS.get(gate, 100.0)
