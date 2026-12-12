"""Real SDK + local TLS fixture. NOT real S3/IAM/server qualification."""

import json

import pytest

from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_artifact_store import ABC_SHA, INPUT_URI, profile


def connect(fixture, **changes):
    return S3RemoteArtifactStore.connect(
        profile(endpoint_url=fixture.endpoint_url, ca_bundle=fixture.ca_bundle, **changes),
        access_key="synthetic", secret_key="synthetic-not-a-secret",
    )


def test_real_sdk_conditional_write_lost_reply_and_pinned_read(tmp_path):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        fixture.seed("data/input.bin", b"new", "v2")
        output = tmp_path / "input.bin"
        store.download_file(INPUT_URI, output, checksum=ABC_SHA, size_bytes=3)
        assert output.read_bytes() == b"abc"
        fixture.drop_put_reply = True
        uri = store.publish_file(output, "s3://test-bucket/runs/model.bin", checksum=ABC_SHA)
        assert store.publish_file(output, "s3://test-bucket/runs/model.bin", checksum=ABC_SHA) == uri
        with store.open_reader(uri) as body:
            assert body.read() == b"abc"
        assert len([key for key, _ in fixture.objects if key == "runs/model.bin"]) == 1


@pytest.mark.parametrize("fault", ["truncate", "deny", "redirect", "wrong-ca", "wrong-credentials"])
def test_transport_failure_never_commits_local_file(tmp_path, fault):
    with s3_https_fixture(tmp_path) as fixture:
        fixture.seed("data/input.bin", b"abc", "v1")
        fixture.truncate = fault == "truncate"
        fixture.deny_prefix = "data/" if fault == "deny" else None
        fixture.redirect = fault == "redirect"
        config = profile(endpoint_url=fixture.endpoint_url, ca_bundle=None if fault == "wrong-ca" else fixture.ca_bundle)
        with S3RemoteArtifactStore.connect(
            config, access_key="wrong" if fault == "wrong-credentials" else "synthetic",
            secret_key="synthetic-not-a-secret",
        ) as store:
            with pytest.raises(S3ArtifactStoreError):
                store.download_file(INPUT_URI, tmp_path / "output.bin", checksum=ABC_SHA, size_bytes=3)
        assert not (tmp_path / "output.bin").exists()
        assert not list(tmp_path.glob("*.part"))


def test_manifest_is_last_and_partial_publication_can_be_retried(tmp_path):
    data = tmp_path / "local"
    data.mkdir()
    (data / "native.pt").write_bytes(b"abc")
    (data / "card.json").write_text('{"synthetic":true}', encoding="utf-8")
    with s3_https_fixture(tmp_path) as fixture, connect(fixture, max_object_bytes=16384) as store:
        manifest_uri = "s3://test-bucket/runs/run-1/manifest.json"
        fixture.fail_put_key = "runs/run-1/manifest.json"
        args = dict(local_root=data, files={"native": data / "native.pt", "card": data / "card.json"},
                    destination_uri=manifest_uri, source_run_id="run-1", order_checksum=ABC_SHA)
        with pytest.raises(S3ArtifactStoreError):
            store.publish_manifest(**args)
        assert fixture.latest and "runs/run-1/manifest.json" not in fixture.latest
        retained = set(fixture.objects)
        assert (data / "native.pt").read_bytes() == b"abc"
        fixture.fail_put_key = None
        receipt = store.publish_manifest(**args)
        with store.open_reader(receipt["uri"]) as body:
            manifest = json.loads(body.read())
        assert manifest["source_run_id"] == "run-1"
        assert manifest["order_checksum"] == ABC_SHA
        assert set(manifest["objects"]) == {"native", "card"}
        assert retained < set(fixture.objects)
        assert store.publish_manifest(**args) == receipt
        assert len(fixture.objects) == 3
        assert all("versionId=" in obj["uri"] for obj in manifest["objects"].values())


def test_nontraining_acceptance_entrypoint_uses_the_same_adapter(tmp_path):
    from scripts.verify_s3_storage import verify_storage

    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        report = verify_storage(store, prefix="runs/probe", output=tmp_path / "evidence")
        assert report["status"] == "passed"
        assert len(report["checks"]) == 5
        assert not report["production_approved"]
