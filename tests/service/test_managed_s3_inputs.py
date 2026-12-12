"""Production preflight refuses protected prepared copies before remote recheck."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import approved_input


@pytest.mark.parametrize("protected", [True, False])
def test_prepared_copy_storage_is_checked_before_remote_access(tmp_path, protected):
    with approved_input(tmp_path) as (body, config, remote, _):
        cache = tmp_path / "cache"
        # Synthetic storage fault after preparation, never a live enrollment.
        if protected:
            with (cache / ".maintainer-store.json").open("x") as stream:
                stream.write('{"contract":"unverifiable-synthetic-storage"}')
        original = {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()}
        before = list(remote.requests)
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=config)) as api:
            response = api.post("/production-orders/validate", json=body)
            assert response.status_code == 200, response.text
            assert response.json()["valid"] is not protected, response.text
            if protected:
                assert remote.requests == before
                submitted = api.post("/production-orders", json=body)
                assert submitted.status_code == 422, submitted.text
                assert remote.requests == before
            else:
                # This retained sample has no dataset contract_id. Its existing
                # valid-but-not-fully-covered preflight result must not change.
                assert response.json()["submission_ready"] is False, response.text
                assert response.json()["error_items"] == []
                assert response.json()["warning_items"][0]["code"] == "DATASET_PREFLIGHT_NOT_APPLICABLE"
                assert len(remote.requests) > len(before)
            assert api.get("/production-orders").json()["orders"] == []
            assert api.get("/jobs").json()["jobs"] == []
        assert {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()} == original
