"""Exit codes shared with workloads by value. Workloads never import this package."""

DONE = 0
NOT_IMPLEMENTED = 64
HARDWARE = 70  # the container does not match the job
INTERRUPTED = 75  # a checkpoint exists; retry the run
PLANNED_STOP = 76
NO_RECOVERY_POINT = 77
INCOMPATIBLE = 78
LIMIT_REACHED = 79  # time or money ran out; a retry must not start by itself

# Ended early on purpose or by an outside limit. The run itself has not failed.
STOPPED = frozenset({INTERRUPTED, PLANNED_STOP, LIMIT_REACHED})
