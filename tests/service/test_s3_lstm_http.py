"""Storage materialization + existing local-order HTTP; not direct S3 API input."""

from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore, S3StorageProfile
from scripts.s3_lstm_acceptance import run_minimal_lstm
from tests.service.s3_https_fixture import s3_https_fixture


def test_s3_materialization_lstm_http_and_manifest_publication(tmp_path):
    with s3_https_fixture(tmp_path) as fixture:
        profile = S3StorageProfile(
            name="synthetic", endpoint_url=fixture.endpoint_url, ca_bundle=fixture.ca_bundle,
            bucket="test-bucket", read_prefixes=("acceptance/",), write_prefixes=("acceptance/",),
        )
        with S3RemoteArtifactStore.connect(profile, access_key="synthetic", secret_key="synthetic-not-a-secret") as store:
            result = run_minimal_lstm(store, tmp_path / "lstm", object_prefix="acceptance", bucket="test-bucket")
        assert result["training_epochs"] == 1
        assert result["persistent_materialization_reused"]
        assert result["rematerialized_order_idempotent_replay"]
        assert not result["direct_s3_http_input"]
