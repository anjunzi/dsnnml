"""Persistent source/local mapping through the trusted storage interface."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_artifact_store import ABC_SHA, INPUT_URI
from tests.service.test_s3_https_transport import connect


def reference(**changes):
    return ArtifactRef(**{
        "artifact_id": "synthetic-dataset", "uri": INPUT_URI,
        "kind": "dataset", "format": "parquet", "checksum": ABC_SHA,
        "version": "dataset-v1", "metadata": {"columns": ["x", "y"]},
        **changes,
    })


def test_materialization_survives_reconstruction_without_changing_source(tmp_path):
    source = reference()
    original = source.to_dict()
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        root = tmp_path / "cache"
        first = S3DatasetMaterializer(root, store=store).materialize(source, size_bytes=3)
        second = S3DatasetMaterializer(root, store=store).materialize(source, size_bytes=3)
        assert first.local == second.local
        assert first.local.local_path().read_bytes() == b"abc"
        assert first.local.format == "parquet"
        assert first.source == source == second.source
        assert first.mapping_path == second.mapping_path
        assert first.mapping_path.is_file()
        assert source.to_dict() == original
        assert first.local.uri != source.uri


def test_reuse_only_does_not_download_or_create_a_missing_cache(tmp_path):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        root = tmp_path / "cache"
        materializer = S3DatasetMaterializer(root, store=store)
        with pytest.raises(S3ArtifactStoreError, match="not prepared"):
            materializer.materialize(reference(), size_bytes=3, reuse_only=True)
        assert not root.exists()
        assert not fixture.requests
        prepared = materializer.materialize(reference(), size_bytes=3)
        assert materializer.materialize(reference(), size_bytes=3, reuse_only=True) == prepared


def test_materialization_refuses_linked_root_without_writing_outside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "cache"
    root.symlink_to(outside, target_is_directory=True)
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        with pytest.raises(S3ArtifactStoreError, match="link"):
            S3DatasetMaterializer(root, store=store).materialize(reference(), size_bytes=3)
    assert not list(outside.iterdir())


@pytest.mark.parametrize("target", ["payload", "mapping", "missing", "linked-payload", "linked-mapping"])
def test_bad_entry_is_preserved_and_never_silently_repaired(tmp_path, target):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        materializer = S3DatasetMaterializer(tmp_path / "cache", store=store)
        result = materializer.materialize(reference(), size_bytes=3)
        payload = result.local.local_path()
        if target == "payload":
            payload.write_bytes(b"bad")
        elif target == "mapping":
            data = json.loads(result.mapping_path.read_bytes())
            data["source"]["version"] = "dataset-v2"
            result.mapping_path.write_text(json.dumps(data), encoding="utf-8")
        elif target == "missing":
            payload.unlink()
        else:
            selected = payload if target == "linked-payload" else result.mapping_path
            alternate = tmp_path / "outside-copy"
            alternate.write_bytes(selected.read_bytes())
            selected.unlink()
            selected.symlink_to(alternate)
        before = {p.name: p.read_bytes() for p in result.mapping_path.parent.iterdir()}
        with pytest.raises(S3ArtifactStoreError):
            materializer.materialize(reference(), size_bytes=3)
        assert {p.name: p.read_bytes() for p in result.mapping_path.parent.iterdir()} == before


@pytest.mark.parametrize("revocation", ["server", "profile", "version-gone"])
def test_cache_never_bypasses_current_read_permission_or_missing_version(tmp_path, revocation):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        root = tmp_path / "cache"
        result = S3DatasetMaterializer(root, store=store).materialize(reference(), size_bytes=3)
        if revocation == "server":
            fixture.deny_prefix = "data/"
        elif revocation == "version-gone":
            del fixture.objects[("data/input.bin", "v1")]
            fixture.seed("data/input.bin", b"abc", "v2")
        with connect(fixture, read_prefixes=() if revocation == "profile" else ("data/",)) as current:
            with pytest.raises(S3ArtifactStoreError):
                S3DatasetMaterializer(root, store=current).materialize(reference(), size_bytes=3)
        assert result.local.local_path().read_bytes() == b"abc"


def test_version_and_dataset_identity_do_not_alias_even_with_identical_bytes(tmp_path):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        fixture.seed("data/input.bin", b"abc", "v2")
        materializer = S3DatasetMaterializer(tmp_path / "cache", store=store)
        sources = [reference(), reference(uri=INPUT_URI.replace("v1", "v2")),
                   reference(version="dataset-v2")]
        results = [materializer.materialize(ref, size_bytes=3) for ref in sources]
        assert len({item.local.uri for item in results}) == 3
        assert [item.source for item in results] == sources


def test_two_concurrent_callers_observe_one_complete_mapping(tmp_path):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        root = tmp_path / "cache"
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(S3DatasetMaterializer(root, store=store).materialize,
                                   reference(), size_bytes=3) for _ in range(2)]
            first, second = [future.result(timeout=10) for future in futures]
        assert first == second
        assert first.local.local_path().read_bytes() == b"abc"
        assert not list(root.glob(".pending-*"))


def test_cancellation_during_download_leaves_no_reusable_entry(tmp_path):
    class Cancelled(Exception):
        pass

    checks = 0

    def cancel():
        nonlocal checks
        checks += 1
        if checks == 3:
            raise Cancelled

    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        fixture.seed("data/input.bin", b"abc", "v1")
        root = tmp_path / "cache"
        with pytest.raises(Cancelled):
            S3DatasetMaterializer(root, store=store).materialize(reference(), size_bytes=3, cancel_check=cancel)
        assert not list(root.iterdir())
        result = S3DatasetMaterializer(root, store=store).materialize(reference(), size_bytes=3)
        assert result.local.local_path().read_bytes() == b"abc"


@pytest.mark.parametrize("changes,size", [
    ({"checksum": ""}, 3), ({"format": "../parquet"}, 3), ({"kind": "model"}, 3),
    ({"metadata": {"invalid": float("nan")}}, 3), ({}, True), ({}, 1025),
    ({"uri": "s3://test-bucket/data/input.bin"}, 3),
])
def test_invalid_reference_cannot_publish_an_entry(tmp_path, changes, size):
    with s3_https_fixture(tmp_path) as fixture, connect(fixture) as store:
        root = tmp_path / "cache"
        with pytest.raises(S3ArtifactStoreError):
            S3DatasetMaterializer(root, store=store).materialize(replace(reference(), **changes), size_bytes=size)
        assert not root.exists() or not list(root.iterdir())
