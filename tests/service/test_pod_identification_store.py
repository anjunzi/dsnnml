"""Atomic registration over the real tiny CPU builder, bounded local artifacts."""

import json

import pytest

from dsnnml.service import pod_identification_store as module
from dsnnml.service.pod_identification_execution import build_from_artifacts
from tests.service.test_pod_identification_execution import sources


def test_real_registration_restart_download_without_sources(tmp_path):
    refs = sources(tmp_path)
    root = tmp_path / "owned"
    registered = module.PODIdentificationStore(root).create(*refs, sample_period_seconds=.25)
    identifier = registered["artifact"]["artifact_id"]
    # Source damage after registration does not invalidate the already-owned package.
    (tmp_path / "training.npz").write_bytes(b"source no longer available")
    restarted = module.PODIdentificationStore(root)
    assert restarted.get(identifier) == registered
    assert restarted.download(identifier).startswith(b"PK")
    assert {path.name for path in root.iterdir()} == {identifier}


@pytest.mark.parametrize("fault", ["package", "digest", "record", "publish"])
def test_corruption_or_publish_failure_never_served(tmp_path, monkeypatch, fault):
    refs = sources(tmp_path)
    prepared = build_from_artifacts(*refs, sample_period_seconds=.25)
    monkeypatch.setattr(module, "identify_isolated", lambda *args, **kwargs: prepared)
    root = tmp_path / "owned"
    store = module.PODIdentificationStore(root)
    if fault == "publish":
        def fail(*args):
            raise OSError("injected publish failure")
        monkeypatch.setattr(module.os, "rename", fail)
        with pytest.raises(OSError):
            store.create(*refs, sample_period_seconds=.25)
        assert list(root.iterdir()) == []
        return
    identifier = store.create(*refs, sample_period_seconds=.25)["artifact"]["artifact_id"]
    if fault == "package":
        (root / identifier / "identification.zip").write_bytes(b"bad")
    elif fault == "digest":
        path = root / identifier / "identification.zip"
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
    else:
        path = root / identifier / "record.json"
        record = json.loads(path.read_text())
        record["size_bytes"] = True
        path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError):
        store.download(identifier)


@pytest.mark.parametrize("identifier", ["../elsewhere", "podi-123", "PODI-" + "a" * 32])
def test_id_does_not_resolve_arbitrary_paths(tmp_path, identifier):
    with pytest.raises(ValueError):
        module.PODIdentificationStore(tmp_path).get(identifier)
