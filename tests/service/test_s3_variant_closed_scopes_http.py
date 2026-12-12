"""Qualified v6/v7/v8 profiles do not enable output by default via HTTP."""

import hashlib

import onnx  # noqa: F401 -- preserve the qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.cnn_saved_lstm_output_acceptance import saved_outputs, saved_request
from tests.service.minio_field_publication_acceptance import variant_request
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_s3_derived_pod_publication_contract import derived_pod_configuration
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_publication_config import write_configuration
from tests.service.test_s3_publication_service_cpu import MemoryS3
from tests.service.test_s3_saved_gnn_publication_contract import saved_gnn_configuration


@pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom2d"])
def test_saved_lstm_profile_loading_does_not_enable_output_by_default(trained_source, tmp_path):
    outputs, sdk = saved_outputs(tmp_path)
    try:
        # Loading a valid profile is not explicit runtime enablement.
        with TestClient(create_app(jobs_dir=trained_source.parent)) as api:
            body = saved_request(api, trained_source, tmp_path)
            checked = api.post("/production-orders/validate", json=body)
            assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            done = terminal(api, submitted.json()["job_id"])
            assert done["status"] == "succeeded" and done.get("publication") is None, done
            assert not sdk.puts and not sdk.objects
    finally:
        outputs.store.close()


@pytest.mark.parametrize("derived_pod", [False, True],
                         ids=["saved-gnn-default-local", "derived-pod-default-local"])
def test_unconfigured_graph_profile_does_not_publish(tmp_path, derived_pod):
    configuration = derived_pod_configuration() if derived_pod else saved_gnn_configuration()
    path, digest = write_configuration(tmp_path, configuration)
    config = load_publication_config(path, sha256=digest)
    sdk = MemoryS3()
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    body, data, _, _ = variant_request(tmp_path, "sage-no-pinn", saved_gnn=not derived_pod,
                                      derived_pod=derived_pod)
    original = hashlib.sha256(data.read_bytes()).hexdigest()
    try:
        # Loading a qualified profile is not explicit runtime enablement.
        with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
            checked = api.post("/production-orders/validate", json=body)
            assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
            submitted = api.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            done = terminal(api, submitted.json()["job_id"])
            assert done["status"] == "succeeded" and done.get("publication") is None, done
            assert not sdk.puts and not sdk.objects
        assert hashlib.sha256(data.read_bytes()).hexdigest() == original
    finally:
        outputs.store.close()
