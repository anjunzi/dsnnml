"""No-training filesystem regression for deep checkpoint import destinations."""

import hashlib
import os

import pytest

from dsnnml.service.anomaly_search_import import _copy_verified
from dsnnml.service.cnn_search_evidence import _io_path, _regular_file


@pytest.mark.skipif(os.name != "nt", reason="Windows path handling regression")
def test_verified_checkpoint_copy_to_long_destination(tmp_path):
    source = tmp_path / "source.pt"
    content = b"checkpoint-copy-probe"
    source.write_bytes(content)
    parent = tmp_path
    while len(str(parent)) < 215:
        parent = parent / "checkpoint_segment"
    target = parent / ("a" * 65 + ".pt")
    assert len(str(target)) > 260
    _copy_verified(source, target, hashlib.sha256(content).hexdigest(), lambda: None)
    assert _regular_file(target).read_bytes() == content
    copied = parent / ("b" * 65 + ".pt")
    _copy_verified(target, copied, hashlib.sha256(content).hexdigest(), lambda: None)
    assert _io_path(copied).read_bytes() == content
    assert source.read_bytes() == content


@pytest.mark.skipif(os.name != "nt", reason="Windows path handling regression")
def test_long_checkpoint_store_save_load_prune_clear_without_training(tmp_path):
    from dsnnml.training.resume_checkpoint import RunCheckpointStore
    root = tmp_path
    while len(str(root)) < 215:
        root = root / "checkpoint_segment"
    store = RunCheckpointStore(root, component="test", node_id="node", execution_fingerprint="x")
    first = store.save({"value": 1}, completed_epoch=1)
    second = store.save({"value": 2}, completed_epoch=2)
    assert len(str(second)) > 260
    assert not _io_path(first).exists()
    payload, status = store.load(root)
    assert status == "restored" and payload["value"] == 2
    store.clear()
    assert not _io_path(second).exists()
    assert not _io_path(store.manifest_path).exists()
