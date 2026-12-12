"""Custom output admission tests must verify business results, not status alone."""

from types import SimpleNamespace

import pytest

from dsnnml.service import compute_device, job_manager
from tests.service import test_s3_custom_lstm_http as entry


@pytest.mark.parametrize("report", [dict(valid=False, submission_ready=False), dict(valid=True, submission_ready=False)])
def test_positive_preflight_must_not_accept_business_rejection(tmp_path, monkeypatch, report):
    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, **kwargs):
            if url == "/production-orders/validate":
                return SimpleNamespace(status_code=200, json=lambda: report, text="synthetic rejected preflight")
            raise RuntimeError("test incorrectly proceeded beyond rejected preflight")

    monkeypatch.setattr(entry, "create_app", lambda **kw: None)
    monkeypatch.setattr(entry, "TestClient", lambda _: Client())
    with pytest.raises(AssertionError):
        entry.test_custom_lstm_original_definition_and_artifacts_survive_publication_retry(tmp_path)


def test_custom_gpu_rejection_must_not_be_hardware_unavailability(tmp_path, monkeypatch):
    # Simulate a regressed static gate and a CPU-only observer, without probing
    # or using any actual GPU. The original 422-only check falsely accepts it.
    monkeypatch.setattr(compute_device, "ensure_candidate_device", lambda *args: None)
    monkeypatch.setattr(job_manager, "ensure_candidate_device", lambda *args: None)

    def unavailable(*args, **kwargs):
        raise compute_device.ComputeDeviceError("COMPUTE_DEVICE_UNAVAILABLE", "synthetic unavailable device", requested="cuda:0")

    monkeypatch.setattr(compute_device.ComputeDeviceRuntime, "resolve", unavailable)
    with pytest.raises(AssertionError):
        entry.test_custom_output_configuration_does_not_bypass_production_admission(tmp_path, "gpu")
