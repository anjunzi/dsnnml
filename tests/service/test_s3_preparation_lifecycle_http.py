"""Read-only recovery reporting and cancellation at existing HTTP interfaces."""

import onnx  # noqa: F401 -- preserve qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_preparation_retry import failed_prepared_source


@pytest.mark.parametrize("registered", [False, True])
def test_preparation_retry_preview_names_preparer_without_grant_or_write(tmp_path, registered):
    repository, _, _ = failed_prepared_source(tmp_path, registered=registered)
    with TestClient(create_app(jobs_dir=tmp_path)) as api:
        before = repository.get_run_with_order("source-run")
        response = api.post("/jobs/source-run/retry/validate", json={})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["eligible"] is False and result["checkpoint_eligibility"] == "not_evaluated"
        assert "preparation_evidence" in result["pending_checks"]
        assert "preparer_stop" in result["pending_checks"] and "publisher_stop" not in result["pending_checks"]
        assert "准备" in result["issues"][0]["description_zh"]
        assert repository.get_run_with_order("source-run") == before
        assert len(repository.list_runs()) == 1


def test_publisher_retry_preview_keeps_publisher_stop_check(tmp_path):
    from tests.service.test_s3_publication_settlement import accepted_source

    repository, _, _, sdk = accepted_source(tmp_path)
    try:
        with TestClient(create_app(jobs_dir=tmp_path)) as api:
            before = repository.get_run_with_order("source-run")
            response = api.post("/jobs/source-run/retry/validate", json={})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["eligible"] is False
            assert "publisher_stop" in result["pending_checks"] and "preparer_stop" not in result["pending_checks"]
            assert repository.get_run_with_order("source-run") == before
    finally:
        sdk.close()


def second_prepared_root(repository, config):
    """A separate synthetic order in the same service queue, no training."""
    import hashlib
    import json

    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    parent = repository.get_run("source-run")
    root = repository.jobs_dir / "second-source"
    root.mkdir()
    (root / "step.onnx").write_bytes(b"second-synthetic-model")
    (root / "card.json").write_text(json.dumps(dict(acceptance=parent["acceptance"])), encoding="utf-8")
    order = dict(order_id="second-order")
    initial = dict(job_id="second-source", order_id="second-order", status="pending", submitted_at="2026-11-27T12:00:00+08:00")
    repository.reserve(order=order, job_id="second-source", request_fingerprint="second-synthetic",
                       idempotency_key=None, initial_run=initial)
    repository.upsert_run(dict(initial, status="running", s3_publication_required=parent["s3_publication_required"],
        **{key: parent[key] for key in ("summary", "acceptance", "acceptance_status")}))
    intent = freeze_publication_intent(config=config, source_root=root.absolute(), source_run_id="second-source",
        order_id="second-order", order_checksum="sha256:" + hashlib.sha256(json.dumps(order, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        files={"model": "step.onnx", "model_card": "card.json"})
    with pytest.raises(RuntimeError, match="synthetic preparation failure"):
        with repository.publication_preparation(expected=repository.get_run_with_order("second-source"), intent=intent, config=config):
            raise RuntimeError("synthetic preparation failure")
    repository.settle_publication(expected=repository.get_run_with_order("second-source"), config=None, outcome="failed")


@pytest.mark.parametrize("mode", ["active", "queued"])
def test_prepared_root_http_cancellation_preserves_sources_and_partial_receipts(tmp_path, mode):
    from threading import Event

    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_cnn_api import _wait
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    entered, release = Event(), Event()
    class BlockCardS3(MemoryS3):
        def put_object(self, **request):
            if request["Key"].endswith("model_card.json") and not entered.is_set():
                entered.set()
                if not release.wait(timeout=15):
                    raise TimeoutError("synthetic transport release missing")
            return super().put_object(**request)

    repository, config, source = failed_prepared_source(tmp_path)
    second_prepared_root(repository, config)
    roots = {name: repository.get_run_with_order(name) for name in ("source-run", "second-source")}
    original_files = {str(path): path.read_bytes() for name in roots
                      for path in (repository.jobs_dir / name).iterdir() if path.is_file()}
    sdk = BlockCardS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with TestClient(create_app(jobs_dir=tmp_path, max_workers=1, s3_outputs=S3PublicationService(config, store))) as api:
            try:
                response = api.post("/jobs/source-run/retry", json={"idempotency_key": "active-publication"})
                assert response.status_code == 202, response.text
                active = response.json()["job_id"]
                assert entered.wait(timeout=10)
                target = active
                if mode == "queued":
                    response = api.post("/jobs/second-source/retry", json={"idempotency_key": "queued-publication"})
                    assert response.status_code == 202, response.text
                    target = response.json()["job_id"]
                    assert api.get(f"/jobs/{target}").json()["status"] == "pending"
                response = api.post(f"/jobs/{target}/cancel", json={"reason": "synthetic prepared-root cancellation"})
                assert response.status_code in {200, 202}, response.text
                release.set()
                result = _wait(api, target)
                assert result["status"] == "canceled", result
                closed = repository.get_run(target)
                assert closed["s3_publication_settlement"]["stop_confirmed"] is (mode == "active")
                if mode == "queued":
                    assert "s3_publication_execution" not in closed
                    assert closed["s3_publication"]["receipts"] == {}
                    assert _wait(api, active)["status"] == "succeeded"
                else:
                    assert "model" in closed["s3_publication"]["receipts"]
                    assert any(key.endswith("model.onnx") for key in sdk.objects)
                assert api.post(f"/jobs/{target}/retry", json={}).status_code == 409
            finally:
                release.set()
    from pathlib import Path

    assert {name: repository.get_run_with_order(name) for name in roots} == roots
    assert {name: Path(name).read_bytes() for name in original_files} == original_files
    assert not (source / "_incomplete").exists()
