"""Order isolation before training; no model construction or subprocesses."""

import json

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.cnn_temporal_execution import RUNTIME, _runtime_payload, _runtime_snapshot


def artifact(tmp_path):
    path = tmp_path / "data.npz"
    path.write_bytes(b"opaque-test-binding-not-loaded")
    return ArtifactRef.from_local_file("data", path, kind="dataset", format="npz")


def test_runtime_policy_payload_is_unchanged(tmp_path):
    ref = artifact(tmp_path)
    assert _runtime_payload("run", {}, ref, None) == {
        "contract": "cnn_temporal_v1", "run_id": "run", "recipe_snapshot": {},
        "artifact": ref.to_dict(), "resume_source_run_id": None,
    }


@pytest.mark.parametrize("value", ["", " ", True, 1, {}, "x" * 129, "../other", "a/b", "a\nb"])
def test_invalid_fresh_identity_does_not_publish_snapshot(tmp_path, value):
    ref = artifact(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    with pytest.raises(ValueError, match="order identity"):
        _runtime_snapshot(root, {}, ref, None, value)
    assert list(root.iterdir()) == []


def test_same_order_direct_retry_keeps_identity_and_source(tmp_path):
    ref = artifact(tmp_path)
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    _runtime_snapshot(source, {}, ref, None, "order-a")
    original = (source / RUNTIME).read_bytes()
    _runtime_snapshot(target, {}, ref, source.name, "order-a")
    _runtime_snapshot(target, {}, ref, source.name, "order-a")
    saved = json.loads((target / RUNTIME).read_text(encoding="utf-8"))
    assert saved["initialization"] == {"policy": "fresh", "order_id": "order-a"}
    assert saved["resume_source_run_id"] == "source"
    assert (source / RUNTIME).read_bytes() == original


@pytest.mark.parametrize("source_order,target_order", [
    ("order-a", "order-b"), (None, "order-a"), ("order-a", None),
])
def test_cross_order_or_policy_retry_rejected_before_publication(tmp_path, source_order, target_order):
    ref = artifact(tmp_path)
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    _runtime_snapshot(source, {}, ref, None, source_order)
    original = (source / RUNTIME).read_bytes()
    with pytest.raises(ValueError, match="different immutable runtime contract"):
        _runtime_snapshot(target, {}, ref, source.name, target_order)
    assert list(target.iterdir()) == []
    assert (source / RUNTIME).read_bytes() == original


def test_existing_run_cannot_change_order_in_place(tmp_path):
    ref = artifact(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    _runtime_snapshot(root, {}, ref, None, "order-a")
    original = (root / RUNTIME).read_bytes()
    with pytest.raises(ValueError, match="cannot be changed in place"):
        _runtime_snapshot(root, {}, ref, None, "order-b")
    assert (root / RUNTIME).read_bytes() == original
