# tests/training/test_dataset_version.py
"""数据集版本管理单测（功能拆分 1.2：内容指纹 + 版本登记 + 校验）。"""

import pytest

from dsnnml.training.dataset_version import (
    DatasetRegistry,
    DatasetVersion,
    fingerprint_dataset,
)


def _mk(path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


class TestFingerprint:
    def test_same_content_same_fingerprint(self, tmp_path):
        d1, d2 = tmp_path / "a", tmp_path / "b"
        _mk(d1 / "x.parquet", b"data-1")
        _mk(d2 / "x.parquet", b"data-1")
        assert fingerprint_dataset(d1).fingerprint == fingerprint_dataset(d2).fingerprint

    def test_changed_content_changes_fingerprint(self, tmp_path):
        f = tmp_path / "x.parquet"
        _mk(f, b"v1")
        fp1 = fingerprint_dataset(f).fingerprint
        _mk(f, b"v2")
        assert fingerprint_dataset(f).fingerprint != fp1

    def test_multifile_deterministic(self, tmp_path):
        _mk(tmp_path / "b.parquet", b"bb")
        _mk(tmp_path / "a.parquet", b"aa")
        v = fingerprint_dataset(tmp_path)
        assert v.n_files == 2
        assert set(v.files) == {"a.parquet", "b.parquet"}
        assert v.version_id == v.fingerprint[:12]

    def test_missing_source_raises(self, tmp_path):
        with pytest.raises(ValueError, match="不存在"):
            fingerprint_dataset(tmp_path / "nope")

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(ValueError, match="无"):
            fingerprint_dataset(tmp_path)


class TestRegistry:
    def test_register_and_get(self, tmp_path):
        _mk(tmp_path / "data" / "x.parquet", b"content")
        reg = DatasetRegistry(tmp_path / "registry.json")
        v = reg.register(tmp_path / "data", note="首批")
        assert isinstance(v, DatasetVersion)
        got = reg.get(v.version_id)
        assert got is not None and got.fingerprint == v.fingerprint
        assert got.note == "首批"

    def test_register_idempotent(self, tmp_path):
        _mk(tmp_path / "data" / "x.parquet", b"same")
        reg = DatasetRegistry(tmp_path / "reg.json")
        v1 = reg.register(tmp_path / "data")
        v2 = reg.register(tmp_path / "data")
        assert v1.version_id == v2.version_id
        assert len(reg.list_versions()) == 1

    def test_verify_detects_tamper(self, tmp_path):
        f = tmp_path / "data" / "x.parquet"
        _mk(f, b"orig")
        reg = DatasetRegistry(tmp_path / "reg.json")
        v = reg.register(tmp_path / "data")
        assert reg.verify(tmp_path / "data", v.version_id)
        _mk(f, b"tampered")
        assert not reg.verify(tmp_path / "data", v.version_id)

    def test_two_versions_tracked(self, tmp_path):
        f = tmp_path / "data" / "x.parquet"
        reg = DatasetRegistry(tmp_path / "reg.json")
        _mk(f, b"v1")
        reg.register(tmp_path / "data")
        _mk(f, b"v2")
        reg.register(tmp_path / "data")
        assert len(reg.list_versions()) == 2
