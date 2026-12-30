"""How a run is asked to stop, and how it refuses to go on.

Commands need both names before any training library is loaded, because Unsloth has to be imported
before transformers. So this module imports neither.
"""

import signal


class TrainingHaltedError(RuntimeError):
    """The run must not go on. The last checkpoint is still good."""


class StopFlag:
    """Turns a termination signal into a request that the loop honours at the next boundary."""

    def __init__(self) -> None:
        self.requested = False

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum: int, frame: object) -> None:
        self.requested = True
