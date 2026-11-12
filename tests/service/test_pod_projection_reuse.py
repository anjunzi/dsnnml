"""Completed-stage recovery guards, tiny algebra only; no fitting or training."""

import json

import pytest

from dsnnml.service.pod_projection_node import execute_pod_projection
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_pod_projection_node import context


def test_local_reuse_rechecks_input_bytes(tmp_path):
    ctx = context(tmp_path)
    store = StageManifestStore(tmp_path / "run/stages")
    store.started(ctx)
    store.succeeded(ctx, execute_pod_projection(ctx))
    assert store.restore(ctx) is not None
    ctx.inputs["source"].local_path().write_bytes(b"changed after completion")
    with pytest.raises(ValueError, match="摘要"):
        store.restore(ctx)


@pytest.mark.parametrize("field,value", [("execution_fingerprint", "wrong"), ("projection_sha256", "0" * 64)])
def test_local_descriptor_mismatch_is_not_reused(tmp_path, field, value):
    ctx = context(tmp_path)
    store = StageManifestStore(tmp_path / "run/stages")
    store.started(ctx)
    store.succeeded(ctx, execute_pod_projection(ctx))
    path = next(store.root.glob("*.json"))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"]["stage_state"][field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert store.restore(ctx) is None


def test_projection_never_searches_global_index(tmp_path):
    class Index:
        def candidates(self, **kwargs):
            pytest.fail("projection may reuse only explicitly linked source Runs")

    ctx = context(tmp_path)
    store = StageManifestStore(tmp_path / "run/stages", checkpoint_index=Index())
    assert store.restore(ctx) is None
