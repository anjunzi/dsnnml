"""Exercise the unavailable-source fixture without training a CNN or LSTM."""

import json

import onnx  # noqa: F401 -- qualified native initialization order
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import cnn_temporal_inference_metadata as metadata
from tests.service import test_cnn_temporal_inference_metadata as original


@pytest.mark.parametrize("filename", ["source.npz", "包含 空格的数据.npz"])
@pytest.mark.parametrize("reader_fails", [False, True])
def test_unavailable_source_fixture_uses_domain_path_and_restores_bytes(
        tmp_path, monkeypatch, filename, reader_fails):
    root, parent = tmp_path / "run", tmp_path / "encoder"
    root.mkdir()
    parent.mkdir()
    (parent / "synthetic.pt").write_bytes(b"not-a-model-standin-only")
    description = {"synthetic": "fixture-path-check-not-semantic-qualification"}
    (root / "inference_metadata.json").write_text(json.dumps(description), encoding="utf-8")
    data = tmp_path / filename
    data.write_bytes(b"synthetic-input-not-read-by-reader")
    ref = ArtifactRef.from_local_file("synthetic", data, kind="dataset", format="npz")
    order = {"data_bindings": {"cnn.training_data": ref.to_dict()}}
    before = original.files(tmp_path)
    path_calls, reader_calls = [], []
    resolve = ArtifactRef.local_path

    def observe_path(self, *, verify_checksum=True):
        path_calls.append((self.uri, verify_checksum))
        return resolve(self, verify_checksum=verify_checksum)

    def read(**kwargs):
        reader_calls.append(kwargs)
        assert not data.exists() and not parent.exists()
        if reader_fails:
            raise ValueError("synthetic reader failure")
        return description

    monkeypatch.setattr(ArtifactRef, "local_path", observe_path)
    monkeypatch.setattr(original, "reader_args", lambda value: {"root": root})
    monkeypatch.setattr(metadata, "validate_cnn_temporal_metadata", read)
    target = original.test_cnn_metadata_reader_needs_neither_original_cnn_nor_input_and_never_writes
    try:
        if reader_fails:
            with pytest.raises(ValueError, match="synthetic reader failure"):
                target((root, order, parent))
        else:
            target((root, order, parent))
    finally:
        assert original.files(tmp_path) == before, "fixture did not restore source data and encoder"
    assert path_calls == [(data.as_uri(), False)], "reuse domain URI parsing without rereading source content"
    assert len(reader_calls) == 1
