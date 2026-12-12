"""Check lifecycle rejection and owned-test-process cleanup, without training."""

import multiprocessing
from types import SimpleNamespace

import pytest

from dsnnml.service.s3_artifact_store import S3ArtifactStoreError
from tests.service import test_s3_publication_handoff as handoff
from tests.service import test_s3_publication_preparation as preparation
from tests.service import test_s3_publication_retry as retry


@pytest.mark.parametrize("entry", [preparation, handoff], ids=["preparation", "handoff"])
@pytest.mark.parametrize("mode", ["normal", "ignores-terminate", "kill-timeout"])
def test_owned_exit_fixture_cleanup_is_bounded(tmp_path, monkeypatch, entry, mode):
    class OwnedProcess:
        exitcode = None

        def __init__(self):
            self.events = []

        def start(self):
            self.events.append("start")

        def join(self, timeout=None):
            assert timeout in (20, 5)
            self.events.append(("join", timeout))

        def is_alive(self):
            return self.exitcode is None

        def terminate(self):
            self.events.append("terminate")
            if mode == "normal":
                self.exitcode = -15

        def kill(self):
            self.events.append("kill")
            if mode != "kill-timeout":
                self.exitcode = -9

        def close(self):
            if self.is_alive():
                raise ValueError("cannot close a live owned process")
            self.events.append("close")

    owned = OwnedProcess()
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: SimpleNamespace(Process=lambda **kw: owned))
    test = (entry.test_actual_owned_preparer_exit_is_observed_without_inventing_publisher
            if entry is preparation else entry.test_actual_exit_after_intent_retains_ready_gate_without_publisher_proof)
    # Drive the real fixture's finally branch: the simulated exit never occurs.
    # No real child is spawned and this does not certify an algorithm stop.
    with pytest.raises(AssertionError):
        test(tmp_path)
    assert owned.events.count("kill") == (mode != "normal")
    assert ("close" in owned.events) == (mode != "kill-timeout")
    assert [event for event in owned.events if isinstance(event, tuple)] == (
        [("join", 20), ("join", 5)] if mode == "normal" else [("join", 20), ("join", 5), ("join", 5)]
    )


@pytest.mark.parametrize("fault", ["parent", "file", "cancel"])
@pytest.mark.parametrize("mutation", ["unrelated-error", "unexpected-get"])
def test_queued_rejection_detects_wrong_reason_or_remote_contact(tmp_path, monkeypatch, fault, mutation):
    original = retry.publish
    messages = {
        "parent": "publication ancestor identity changed or is missing",
        "file": "publication source recheck failed",
        "cancel": "publication retry dispatch requires its unused pending gate",
    }

    def bypass_pending_gate(repository, **kwargs):
        if kwargs["expected"]["run"].get("internal_execution_contract") != "s3-publication-retry-v1":
            return original(repository, **kwargs)
        if mutation == "unrelated-error":
            raise S3ArtifactStoreError("unrelated synthetic remote failure")
        # An empty Stubber rejects this call. The original test must still fail
        # even when a replacement error mimics its expected local diagnostic.
        try:
            kwargs["store"]._client.get_object(Bucket="algorithm-test", Key="forbidden", VersionId="fixed-v1")
        except Exception:
            pass
        raise ValueError(messages[fault])

    monkeypatch.setattr(retry, "publish", bypass_pending_gate)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        retry.test_queued_retry_rechecks_sources_and_permissions_before_start_or_put(tmp_path, fault)
