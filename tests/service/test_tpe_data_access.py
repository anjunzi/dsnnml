"""Data policy fails closed before content reads; not a filesystem sandbox."""

import os

import pytest

from dsnnml.service.tpe_data_access import authorize_training_data, normalize_data_roots


def reference(path):
    return {"artifact_id": "data", "uri": str(path), "checksum": "sha256:" + "a" * 64}


def test_allowed_file_uri_and_no_checksum_read(tmp_path):
    path = tmp_path / "data.npz"
    path.write_bytes(b"not-an-npz-and-not-the-declared-hash")
    roots = normalize_data_roots([tmp_path, tmp_path])
    assert roots == (str(tmp_path),)
    assert authorize_training_data(reference(path), roots) == path
    assert authorize_training_data(reference(path.as_uri()), roots) == path


@pytest.mark.parametrize("uri", ["data.npz", "https://example.test/data.npz", "file://server/share/data.npz",
                                "//server/share/data.npz", "\\\\server\\share\\data.npz"])
def test_network_and_relative_paths_rejected_before_file_probe(tmp_path, monkeypatch, uri):
    from dsnnml.service import tpe_data_access

    monkeypatch.setattr(tpe_data_access, "_regular_file", lambda *a: pytest.fail("unauthorized file probe"))
    with pytest.raises(ValueError):
        authorize_training_data(reference(uri), [tmp_path])


@pytest.mark.parametrize("fault", ["disabled", "outside", "traversal", "suffix", "checksum"])
def test_unapproved_data_is_rejected(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_data_access

    root = tmp_path / "allowed"
    root.mkdir()
    path = root / "data.npz"
    path.write_bytes(b"test")
    artifact = reference(path)
    roots = [root]
    if fault == "disabled":
        roots = []
    elif fault == "outside":
        artifact["uri"] = str(tmp_path / "allowed-other" / "data.npz")
    elif fault == "traversal":
        artifact["uri"] = str(root / ".." / "allowed" / "data.npz")
    elif fault == "suffix":
        artifact["uri"] = str(root / "secret.txt")
    else:
        artifact["checksum"] = ""
    monkeypatch.setattr(tpe_data_access, "_regular_file", lambda *a: pytest.fail("rejected file probed"))
    with pytest.raises(ValueError):
        authorize_training_data(artifact, roots)


def test_roots_reject_volume_missing_and_wrong_container(tmp_path):
    for roots in ([tmp_path.anchor], [tmp_path / "missing"], str(tmp_path), [tmp_path] * 17):
        with pytest.raises((ValueError, OSError)):
            normalize_data_roots(roots)


@pytest.mark.skipif(os.name != "nt", reason="Windows alternate data stream syntax")
def test_windows_stream_path_rejected_before_file_probe(tmp_path, monkeypatch):
    from dsnnml.service import tpe_data_access

    monkeypatch.setattr(tpe_data_access, "_regular_file", lambda *a: pytest.fail("stream file probed"))
    with pytest.raises(ValueError):
        authorize_training_data(reference(str(tmp_path / "data.npz") + ":other.npz"), [tmp_path])
