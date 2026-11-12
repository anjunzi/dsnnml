"""Deterministic stop-race seam; no spawned process or trained model."""

import pytest

from dsnnml.training.parallel_hpo import _release


class _Reader:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _ExitingProcess:
    """Terminate races with exit; only join can observe the terminal handle."""
    pid = 1234

    def __init__(self, action, observation):
        self.action = action
        self.observation = observation
        self.exitcode = None
        self.alive = True
        self.closed = False
        self.joins = []
        self.calls = []

    def is_alive(self):
        return self.alive

    def _stop(self, action):
        self.calls.append(action)
        if action == self.action:
            raise PermissionError("owned process exit raced with stop request")

    def terminate(self):
        self._stop("terminate")

    def kill(self):
        self._stop("kill")

    def join(self, timeout):
        self.joins.append(timeout)
        if self.action in self.calls and self.observation != "alive":
            self.alive = False
            self.exitcode = 23 if self.observation == "exited" else None

    def close(self):
        assert not self.alive
        self.closed = True


@pytest.mark.parametrize("action", ["terminate", "kill"])
def test_release_accepts_stop_error_only_after_observed_exit(action):
    process, reader = _ExitingProcess(action, "exited"), _Reader()
    assert _release(process, reader) == {"pid": 1234, "exitcode": 23}
    assert reader.closed and process.closed
    assert process.joins and all(timeout == 2 for timeout in process.joins)


@pytest.mark.parametrize("action", ["terminate", "kill"])
@pytest.mark.parametrize("observation", ["alive", "unknown_exitcode"])
def test_release_stop_error_never_fabricates_exit_receipt(action, observation):
    process, reader = _ExitingProcess(action, observation), _Reader()
    with pytest.raises(PermissionError, match="exit raced"):
        _release(process, reader)
    assert reader.closed and not process.closed
