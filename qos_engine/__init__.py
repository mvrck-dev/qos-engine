"""QOS Engine public package interface.

The package provides quantum circuit parsing, analysis, optimization,
virtualization, estimation, scheduling, execution, and native compiler
acceleration APIs.
"""

from .main import CompilationResult, QOSEngine
from .verification import SemanticVerificationError, verify_small_circuits_equivalent
from .virtualizer.backends.ibm_runtime_backend import IBMRuntimeBackend

__version__ = "0.1.0"

__all__ = [
    "CompilationResult",
    "QOSEngine",
    "IBMRuntimeBackend",
    "SemanticVerificationError",
    "verify_small_circuits_equivalent",
    "__version__",
]
