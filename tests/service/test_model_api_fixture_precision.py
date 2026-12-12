"""Negative API fixtures must identify their fault and release owned resources."""
import hashlib
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import numpy as np
import pytest

from tests.service import test_image_dataset_preflight as image
from tests.service import test_service as service


@pytest.mark.parametrize("fault", ["gpu", "auto", "resume", "options", "bad_digest", "platform", "runner"])
def test_image_rejection_fixture_has_valid_data_and_only_requested_digest_fault(tmp_path, monkeypatch, fault):
    reached = RuntimeError("synthetic request captured before HTTP")

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, endpoint, json):
            path = tmp_path / "images.npz"
            with np.load(path, allow_pickle=False) as arrays:
                assert set(arrays.files) == {"images", "labels", "source_indices", "split"}
                assert arrays["images"].shape == (1000, 3, 32, 32)
                assert np.unique(arrays["source_indices"]).size == 1000
                np.testing.assert_array_equal(np.bincount(arrays["split"]), [800, 100, 100])
            digest = json["data_bindings"]["image.training_data"]["checksum"]
            actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            assert (digest == actual) is (fault != "bad_digest")
            raise reached

    monkeypatch.setattr(image, "create_app", lambda **kwargs: None)
    monkeypatch.setattr(image, "TestClient", lambda app: Client())
    with pytest.raises(RuntimeError) as caught:
        image.test_image_order_rejects_unsupported_requests_before_reservation(tmp_path, monkeypatch, fault)
    assert caught.value is reached


def test_image_rejection_fixture_does_not_accept_an_unrelated_422(tmp_path, monkeypatch):
    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, endpoint, json):
            return SimpleNamespace(status_code=200 if endpoint.endswith("validate") else 422,
                text="unrelated synthetic file failure", json=lambda: {"submission_ready": False})

        def get(self, endpoint):
            return SimpleNamespace(json=lambda: {"jobs": [], "orders": []})

    monkeypatch.setattr(image, "create_app", lambda **kwargs: None)
    monkeypatch.setattr(image, "TestClient", lambda app: Client())
    with pytest.raises(AssertionError, match="unrelated synthetic file failure"):
        image.test_image_order_rejects_unsupported_requests_before_reservation(tmp_path, monkeypatch, "options")


@pytest.mark.parametrize("failure", ["submit", "wait"])
def test_isolated_shutdown_fixture_closes_manager_when_start_observation_fails(tmp_path, monkeypatch, failure):
    closed = []
    error = OSError("synthetic " + failure + " failure")

    def submit(**kwargs):
        if failure == "submit":
            raise error
        return [{"job_id": "synthetic"}]

    def wait(*args):
        raise error

    manager = SimpleNamespace(submit_production_order=submit, shutdown=lambda **kwargs: closed.append(kwargs))
    monkeypatch.setattr(service, "JobManager", lambda **kwargs: manager)
    monkeypatch.setattr(service, "_wait_path", wait)
    with pytest.raises(OSError) as caught:
        service.TestIsolatedRunner().test_process_mode_shutdown_cancels_active_child(tmp_path, None)
    assert caught.value is error and closed == [{"wait": True}]


@pytest.mark.parametrize("failure", [False, True])
def test_terminal_restart_fixture_closes_manager_even_if_read_fails(tmp_path, monkeypatch, failure):
    closed = []
    error = OSError("synthetic terminal read failure")

    def get(job):
        if failure:
            raise error
        return {"status": service.JobStatus.SUCCEEDED}

    manager = SimpleNamespace(get=get, shutdown=lambda: closed.append(True))
    monkeypatch.setattr(service, "JobManager", lambda **kwargs: manager)
    monkeypatch.setattr(service.TestOrphanRecovery, "_seed_status", lambda *args: None)
    if failure:
        with pytest.raises(OSError) as caught:
            service.TestOrphanRecovery().test_terminal_jobs_untouched_on_restart(tmp_path)
        assert caught.value is error
    else:
        service.TestOrphanRecovery().test_terminal_jobs_untouched_on_restart(tmp_path)
    assert closed == [True]
