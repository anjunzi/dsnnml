"""Prove negative acceptance tests fail for the wrong rejection boundary."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.service import test_s3_artifact_store as adapter
from tests.service import test_s3_service_config as entry


def test_invalid_reference_test_detects_a_bypassed_location_gate(monkeypatch):
    # Simulate a missing location gate in memory only. The SDK still has no
    # network responses; a generic wrapped SDK failure must not count as scope
    # rejection. No source file or real S3 client is changed.
    monkeypatch.setattr(adapter.S3RemoteArtifactStore, "_location", lambda *a, **k: ("data/a", "v1"))
    with pytest.raises(AssertionError):
        adapter.test_invalid_references_never_contact_storage("s3://other-bucket/data/a?versionId=v1")


@pytest.mark.parametrize("fault", ["missing-digest", "public-host", "process", "overlapping-jobs"])
def test_unsafe_launch_test_rejects_an_unrelated_exit_two(tmp_path, monkeypatch, fault):
    # Isolate diagnostic specificity, not the genuine launch qualification.
    monkeypatch.setattr(entry, "load_s3_config", lambda *a, **k: SimpleNamespace(open_inputs=lambda **kw: nullcontext()))
    monkeypatch.setattr(entry, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(
        returncode=2, stdout="", stderr="unrelated missing credentials")))
    with pytest.raises(AssertionError):
        entry.test_s3_server_rejects_unsafe_launch_before_creating_tasks(tmp_path, fault)
