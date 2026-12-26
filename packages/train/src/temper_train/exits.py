"""Process exit codes. The cloud entrypoint interprets the same numbers."""

DONE = 0
NOT_IMPLEMENTED = 64
INTERRUPTED = 75  # a complete checkpoint exists and the run should be retried
PLANNED_STOP = 76  # stopped on request after a named checkpoint
NO_RECOVERY_POINT = 77  # the run exists but nothing in it can be restored
INCOMPATIBLE = 78  # the checkpoint belongs to a different training configuration
