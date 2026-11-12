from __future__ import annotations

import hashlib

import httpx
import pytest

from dsnnml.service.remote_artifact_store import (
    HTTPSArtifactStoreError,
    HTTPSRemoteArtifactStore,
)


@pytest.mark.parametrize("timeout", [True, 0, -1, "30", float("nan"), float("inf"), -float("inf")])
def test_https_store_rejects_invalid_timeout_before_requests(timeout):
    transport = httpx.MockTransport(lambda request: pytest.fail("invalid configuration must not send requests"))
    with pytest.raises(ValueError, match="finite and positive"):
        HTTPSRemoteArtifactStore.for_test(
            allowed_origins=("https://objects.example",), transport=transport, timeout_seconds=timeout,
        )


def test_configured_timeout_applies_to_download_publish_and_collision_probe(tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    methods = []

    def handler(request):
        methods.append(request.method)
        assert request.extensions["timeout"] == dict(connect=7.25, read=7.25, write=7.25, pool=7.25)
        if request.method == "PUT":
            request.read()
            return httpx.Response(412)
        return httpx.Response(200, headers={"X-Content-SHA256": digest}, content=b"model")

    with HTTPSRemoteArtifactStore.for_test(
        allowed_origins=("https://objects.example",), transport=httpx.MockTransport(handler), timeout_seconds=7.25,
    ) as store:
        with store.open_reader("https://objects.example/input.bin") as reader:
            assert reader.read() == b"model"
        store.publish_file(source, "https://objects.example/output.bin", checksum="sha256:" + digest)
    assert methods == ["GET", "PUT", "HEAD"]


def test_https_store_rejects_unsafe_or_unallowlisted_origins():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"ok"))
    with pytest.raises(ValueError, match="https"):
        HTTPSRemoteArtifactStore.for_test(
            allowed_origins=("http://objects.example",),
            transport=transport,
        )
    store = HTTPSRemoteArtifactStore.for_test(
        allowed_origins=("https://objects.example",),
        transport=transport,
    )
    try:
        with pytest.raises(ValueError, match="allowlisted"):
            store.open_reader("https://other.example/input.bin")
        with pytest.raises(ValueError, match="credential-free"):
            store.open_reader("https://user:secret@objects.example/input.bin")
    finally:
        store.close()


def test_https_store_streams_input_without_following_redirects():
    calls = []

    def handler(request):
        calls.append((request.method, str(request.url)))
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "https://other.example/private"})
        return httpx.Response(200, content=b"abcdef")

    store = HTTPSRemoteArtifactStore.for_test(
        allowed_origins=("https://objects.example",),
        transport=httpx.MockTransport(handler),
    )
    try:
        with store.open_reader("https://objects.example/input.bin?signature=hidden") as reader:
            assert reader.read(2) == b"ab"
            assert reader.read(10) == b"cdef"
            assert reader.read(1) == b""
        with pytest.raises(HTTPSArtifactStoreError, match="status 302"):
            store.open_reader("https://objects.example/redirect")
    finally:
        store.close()
    assert calls[0][0] == "GET"


def test_https_store_publishes_with_immutable_checksum_headers(tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    captured = {}

    def handler(request):
        captured["method"] = request.method
        captured["headers"] = dict(request.headers)
        captured["body"] = request.read()
        return httpx.Response(201)

    store = HTTPSRemoteArtifactStore.for_test(
        allowed_origins=("https://objects.example",),
        transport=httpx.MockTransport(handler),
    )
    try:
        store.publish_file(
            source,
            "https://objects.example/outputs/model.bin",
            checksum=f"sha256:{digest}",
        )
    finally:
        store.close()

    assert captured["method"] == "PUT"
    assert captured["headers"]["if-none-match"] == "*"
    assert captured["headers"]["x-content-sha256"] == digest
    assert captured["body"] == b"model"


@pytest.mark.parametrize("same_checksum", [True, False])
def test_https_store_reconciles_collision_only_with_proven_checksum(
    tmp_path,
    same_checksum,
):
    source = tmp_path / "model.bin"
    source.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()

    def handler(request):
        if request.method == "PUT":
            request.read()
            return httpx.Response(412)
        return httpx.Response(
            200,
            headers={"X-Content-SHA256": digest if same_checksum else "0" * 64},
        )

    store = HTTPSRemoteArtifactStore.for_test(
        allowed_origins=("https://objects.example",),
        transport=httpx.MockTransport(handler),
    )
    try:
        if same_checksum:
            store.publish_file(
                source,
                "https://objects.example/outputs/model.bin",
                checksum=f"sha256:{digest}",
            )
        else:
            with pytest.raises(HTTPSArtifactStoreError, match="status 412"):
                store.publish_file(
                    source,
                    "https://objects.example/outputs/model.bin",
                    checksum=f"sha256:{digest}",
                )
    finally:
        store.close()
