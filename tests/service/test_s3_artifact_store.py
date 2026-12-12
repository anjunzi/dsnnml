"""SDK-boundary tests; these do not qualify a real S3/MinIO server."""

import io

import boto3
import pytest
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import Stubber

from dsnnml.service.s3_artifact_store import (
    S3ArtifactStoreError,
    S3RemoteArtifactStore,
    S3StorageProfile,
)

ABC_SHA = "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
INPUT_URI = "s3://test-bucket/data/input.bin?versionId=v1"


def test_empty_query_only_allowed_for_unversioned_publication_destination():
    store = S3RemoteArtifactStore(profile(), client=object())
    assert store._location("s3://test-bucket/runs/model.bin", write=True, pinned=False) == ("runs/model.bin", None)
    for uri in ("s3://test-bucket/data/input.bin", "s3://test-bucket/data/input.bin?versionId=v1&"):
        with pytest.raises(S3ArtifactStoreError, match="invalid or outside"):
            store._location(uri)


def profile(**changes):
    return S3StorageProfile(**{
        "name": "test", "endpoint_url": "https://s3.example.invalid",
        "bucket": "test-bucket", "read_prefixes": ("data/", "runs/"),
        "write_prefixes": ("runs/",), "max_object_bytes": 1024,
        **changes,
    })


def client():
    return boto3.client(
        "s3", endpoint_url="https://s3.example.invalid", region_name="us-east-1",
        aws_access_key_id="synthetic", aws_secret_access_key="synthetic-not-a-secret",
        config=Config(retries={"total_max_attempts": 1}, proxies={}),
    )


def test_get_requires_and_returns_the_exact_version():
    sdk = client()
    with Stubber(sdk) as stub:
        stub.add_response("get_object", {
            "VersionId": "v1", "ContentLength": 3,
            "Body": StreamingBody(io.BytesIO(b"abc"), 3),
        }, {"Bucket": "test-bucket", "Key": "data/input.bin", "VersionId": "v1"})
        with S3RemoteArtifactStore(profile(), client=sdk) as store:
            with store.open_reader("s3://test-bucket/data/input.bin?versionId=v1") as stream:
                assert stream.read(2) == b"ab"
                assert stream.read(2) == b"c"
                assert stream.read(2) == b""
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("collision", [False, True])
@pytest.mark.parametrize("readback", [b"abc", b"bad"])
def test_publication_requires_fixed_version_full_readback(tmp_path, collision, readback):
    source = tmp_path / "model.bin"
    source.write_bytes(b"abc")
    sdk = client()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(profile(), client=sdk) as store:
        if collision:
            stub.add_client_error("put_object", "PreconditionFailed", http_status_code=412)
            stub.add_response("head_object", {"VersionId": "out-v1", "ContentLength": 3},
                              {"Bucket": "test-bucket", "Key": "runs/model.bin"})
        else:
            stub.add_response("put_object", {"VersionId": "out-v1"})
        stub.add_response("get_object", {
            "VersionId": "out-v1", "ContentLength": 3,
            "Body": StreamingBody(io.BytesIO(readback), 3),
        }, {"Bucket": "test-bucket", "Key": "runs/model.bin", "VersionId": "out-v1"})
        if readback == b"abc":
            assert store.publish_file(source, "s3://test-bucket/runs/model.bin", checksum=ABC_SHA) == (
                "s3://test-bucket/runs/model.bin?versionId=out-v1"
            )
        else:
            with pytest.raises(S3ArtifactStoreError, match="checksum"):
                store.publish_file(source, "s3://test-bucket/runs/model.bin", checksum=ABC_SHA)
        assert source.read_bytes() == b"abc"
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("payload,checksum,size,accepted", [
    (b"abc", ABC_SHA, 3, True),
    (b"abd", ABC_SHA, 3, False),
    (b"abc", ABC_SHA, 4, False),
])
def test_download_commits_only_exact_complete_bytes(tmp_path, payload, checksum, size, accepted):
    sdk = client()
    destination = tmp_path / "input.parquet"
    with Stubber(sdk) as stub, S3RemoteArtifactStore(profile(), client=sdk) as store:
        stub.add_response("get_object", {
            "VersionId": "v1", "ContentLength": len(payload),
            "Body": StreamingBody(io.BytesIO(payload), len(payload)),
        }, {"Bucket": "test-bucket", "Key": "data/input.bin", "VersionId": "v1"})
        if accepted:
            store.download_file(INPUT_URI, destination, checksum=checksum, size_bytes=size)
            assert destination.read_bytes() == b"abc"
        else:
            with pytest.raises(S3ArtifactStoreError):
                store.download_file(INPUT_URI, destination, checksum=checksum, size_bytes=size)
            assert list(tmp_path.iterdir()) == []
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("uri", [
    "s3://test-bucket/data/a", "s3://test-bucket/data/a?versionId=null",
    "s3://test-bucket/data/a?versionId=", "s3://test-bucket/data/a?versionId=v&versionId=w",
    "s3://other-bucket/data/a?versionId=v", "s3://test-bucket/data-other/a?versionId=v",
    "s3://test-bucket/data/a?versionId=v&signature=secret", "https://test-bucket/data/a",
    "s3://test-bucket/data/a?versionId=v#fragment", "s3://test-bucket/data/a%0A?versionId=v",
])
def test_invalid_references_never_contact_storage(uri):
    class ForbiddenClient:
        calls = 0

        def get_object(self, **kwargs):
            self.calls += 1
            raise RuntimeError("synthetic SDK call must not occur")

        def close(self):
            pass

    sdk = ForbiddenClient()
    with S3RemoteArtifactStore(profile(), client=sdk) as store:
        with pytest.raises(S3ArtifactStoreError) as caught:
            store.open_reader(uri)
        assert sdk.calls == 0
        expected = ("S3 requires a fixed non-null object version"
                    if uri.endswith(("versionId=null", "versionId="))
                    else "S3 reference is invalid or outside profile scope")
        assert str(caught.value) == expected


@pytest.mark.parametrize("version,length", [("v2", 3), ("null", 3), ("v1", 1025), ("v1", 0)])
def test_wrong_response_version_or_length_is_rejected(version, length):
    sdk = client()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(profile(), client=sdk) as store:
        stub.add_response("get_object", {
            "VersionId": version, "ContentLength": length,
            "Body": StreamingBody(io.BytesIO(b"abc"), 3),
        })
        with pytest.raises(S3ArtifactStoreError, match="version or size"):
            store.open_reader(INPUT_URI)


def test_permission_error_has_no_fallback_or_sensitive_exception_text():
    sdk = client()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(profile(), client=sdk) as store:
        stub.add_client_error("get_object", "AccessDenied", "sensitive-signed-url", http_status_code=403)
        with pytest.raises(S3ArtifactStoreError) as caught:
            store.open_reader(INPUT_URI)
        assert "sensitive" not in str(caught.value)
        assert caught.value.__suppress_context__


def test_canceled_download_never_commits_or_removes_existing_files(tmp_path):
    sdk = client()
    existing = tmp_path / "keep.bin"
    existing.write_bytes(b"keep")

    def cancel():
        raise InterruptedError("synthetic cancellation")

    with Stubber(sdk) as stub, S3RemoteArtifactStore(profile(), client=sdk) as store:
        stub.add_response("get_object", {
            "VersionId": "v1", "ContentLength": 3,
            "Body": StreamingBody(io.BytesIO(b"abc"), 3),
        })
        with pytest.raises(InterruptedError):
            store.download_file(INPUT_URI, tmp_path / "new.bin", checksum=ABC_SHA, size_bytes=3, cancel_check=cancel)
        assert [p.name for p in tmp_path.iterdir()] == ["keep.bin"]
        assert existing.read_bytes() == b"keep"


def test_real_client_factory_requires_explicit_credentials_and_https():
    with pytest.raises(ValueError, match="HTTPS"):
        profile(endpoint_url="http://127.0.0.1:9000")
    with pytest.raises(ValueError, match="credentials"):
        S3RemoteArtifactStore.connect(profile(), access_key="", secret_key="")


def test_publication_cancellation_preserves_local_source(tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"abc")

    def cancel():
        raise InterruptedError("synthetic cancellation")

    sdk = client()
    with Stubber(sdk), S3RemoteArtifactStore(profile(), client=sdk) as store:
        with pytest.raises(InterruptedError):
            store.publish_file(source, "s3://test-bucket/runs/model.bin", checksum=ABC_SHA, cancel_check=cancel)
    assert source.read_bytes() == b"abc"
