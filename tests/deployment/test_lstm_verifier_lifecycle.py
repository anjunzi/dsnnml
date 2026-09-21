"""The standalone verifier must release its own job on a polling deadline."""

import pytest

from scripts.verify_minimal_lstm_dataset import _wait_terminal


class ClientProbe:
    def __init__(self, status):
        self.status = status
        self.cancellations = []

    def get(self, path):
        assert path == "/jobs/owned-job"
        return self

    def raise_for_status(self):
        pass

    def json(self):
        return {"status": self.status}

    def post(self, path, json):
        self.cancellations.append((path, json))
        return self


def test_poll_deadline_cancels_only_the_owned_job():
    client = ClientProbe("running")
    with pytest.raises(TimeoutError):
        _wait_terminal(client, "owned-job", 0)
    assert client.cancellations == [
        ("/jobs/owned-job/cancel", {"reason": "minimal LSTM verifier timed out"})
    ]


@pytest.mark.parametrize("status", ["succeeded", "failed", "canceled"])
def test_terminal_job_is_not_canceled(status):
    client = ClientProbe(status)
    assert _wait_terminal(client, "owned-job", 1) == {"status": status}
    assert client.cancellations == []
