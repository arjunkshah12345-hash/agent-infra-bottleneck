"""IC3 VM-less light path prototype.

Content-addressed workspace tip + fail-closed classifier + host-side
interpreter for light tools; heavy tools promote a pluggable sandbox backend.
"""

from .cas import WorkspaceCAS, SnapshotId
from .classify import classify, Eligibility, RejectReason, MAX_LIGHT_READ_BYTES
from .engine import Session, ExecResult, LocalContainerBackend
from .interp import interpret, LightPathReject

__all__ = [
    "WorkspaceCAS",
    "SnapshotId",
    "classify",
    "Eligibility",
    "RejectReason",
    "MAX_LIGHT_READ_BYTES",
    "Session",
    "ExecResult",
    "LocalContainerBackend",
    "interpret",
    "LightPathReject",
]

__version__ = "0.5.0"  # r5: admit==runtime, OH ACI cat -n, editor fidelity, SWE v0.7 editor, bash head -N / BRE \|
