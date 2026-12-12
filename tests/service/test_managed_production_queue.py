"""HTTP queue admission must recheck data storage before real CPU execution.

Only the external S3 SDK is simulated. The holder runs the original one-epoch
LSTM executor; no internal queue, runner or repository is replaced.
"""
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.http_acceptance_support import wait_for_job
from tests.service.installed_publication_budget_acceptance import setup
from tests.service.installed_publication_queue_acceptance import GatedS3


@pytest.mark.parametrize("changed", [True, False])
def test_queued_storage_is_rechecked_and_terminal_state_survives_reopen(tmp_path, changed):
    root = tmp_path / "queue"
    config, _, unused, body, runner = setup(root)
    unused.store.close()
    sdk = GatedS3()
    sdk.fail_card_once = False
    sdk.armed = True
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    source = root / "windows.parquet"
    target_dir = root / "target-data"
    target_dir.mkdir()
    target = target_dir / "windows.parquet"
    original = source.read_bytes()
    target.write_bytes(original)
    queued_body = deepcopy(body)
    queued_body["name"] = "Queued storage boundary changes"
    queued_body["data_bindings"]["network.training_data"]["uri"] = target.as_uri()
    jobs = root / "jobs"
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, max_workers=1, s3_outputs=outputs)) as api:
            try:
                holder_response = api.post("/production-orders", json=body)
                assert holder_response.status_code == 202, holder_response.text
                holder = holder_response.json()["job_id"]
                assert sdk.entered.wait(30), "holder did not reach external SDK barrier"
                response = api.post("/production-orders", json=queued_body)
                assert response.status_code == 202, response.text
                child = response.json()["job_id"]
                assert api.get(f"/jobs/{child}").json()["status"] == "pending"
                # Fresh synthetic fault only: not enrollment or stop evidence.
                # No existing marker, dataset or historical Run is overwritten.
                if changed:
                    with (target_dir / ".maintainer-store.json").open("x") as stream:
                        stream.write('{"contract":"unverifiable-synthetic-storage"}')
            finally:
                sdk.release.set()
            assert wait_for_job(api, holder)["status"] == "succeeded"
            terminal = wait_for_job(api, child)
            assert terminal["status"] == ("failed" if changed else "succeeded"), terminal
            if changed:
                assert "维护任务卷" in terminal["error"], terminal
                assert api.get(f"/jobs/{child}/events").json() == []
                preview = api.post(f"/jobs/{child}/retry/validate", json={})
                assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
                retry = api.post(f"/jobs/{child}/retry", json={"idempotency_key": "no-training-fallback"})
                assert retry.status_code == 409, retry.text
            else:
                assert api.get(f"/jobs/{child}/events").json()
            assert source.read_bytes() == target.read_bytes() == original
            assert len(api.get("/jobs").json()["jobs"]) == 2
        with TestClient(create_app(jobs_dir=jobs)) as api:
            assert api.get(f"/jobs/{child}").json()["status"] == terminal["status"]
            if changed:
                assert "维护任务卷" in api.get(f"/jobs/{child}").json()["error"]
                assert api.get(f"/jobs/{child}/events").json() == []
                retry = api.post(f"/jobs/{child}/retry", json={"idempotency_key": "reopen-no-fallback"})
                assert retry.status_code == 409, retry.text
            assert len(api.get("/jobs").json()["jobs"]) == 2
    finally:
        sdk.release.set()
        outputs.store.close()
