"""QOS Engine public package interface.

The package provides quantum circuit parsing, analysis, optimization,
virtualization, estimation, scheduling, execution, and native compiler
acceleration APIs.
"""

from .main import CompilationResult, QOSEngine
from .runtime.mitigator import ReadoutMitigator, ZeroNoiseExtrapolator
from .runtime.profiler import QubitTimelineProfiler, TimelineProfile
from .runtime.variational import VariationalBatchRunner
from .verification import SemanticVerificationError, verify_small_circuits_equivalent
from .virtualizer.backends.braket_backend import BraketBackend
from .virtualizer.backends.ibm_runtime_backend import IBMRuntimeBackend
from .virtualizer.backends.ionq_backend import IonQBackend

__version__ = "0.1.0"

__all__ = [
    "BraketBackend",
    "CompilationResult",
    "IBMRuntimeBackend",
    "IonQBackend",
    "QOSEngine",
    "QubitTimelineProfiler",
    "ReadoutMitigator",
    "SemanticVerificationError",
    "TimelineProfile",
    "VariationalBatchRunner",
    "ZeroNoiseExtrapolator",
    "verify_small_circuits_equivalent",
    "__version__",
]
