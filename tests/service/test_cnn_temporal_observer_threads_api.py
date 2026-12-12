"""Producer runtime identity is not the readonly observer's thread budget."""
import hashlib
import io
import json

import numpy as np
import pytest
import torch

from tests.service.test_cnn_temporal_semantics_source_authority_api import live_chain  # noqa: F401
from tests.service.test_cnn_temporal_source import files


@pytest.fixture(scope="module", autouse=True)
def producer_threads():
    previous = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("OMP_NUM_THREADS", "8")
        env.setenv("MKL_NUM_THREADS", "8")
        torch.set_num_threads(8)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def test_single_thread_observer_accepts_eight_thread_producer(live_chain):  # noqa: F811
    from dsnnml.service.cnn_temporal_semantics_process import _CPU_ENV, TIMEOUT_SECONDS

    client, root, source, data = live_chain
    with np.load(root / "cnn_temporal_features.npz", allow_pickle=False) as bundle:
        descriptor = json.loads(bundle["metadata"].tobytes())["descriptor"]
    assert descriptor["implementation"]["torch_threads"] == 8
    assert _CPU_ENV["OMP_NUM_THREADS"] == "1" and TIMEOUT_SECONDS == 45
    before = files(root), files(source), files(data)
    public = client.get(f"/jobs/{root.name}").json()
    response = client.post(f"/jobs/{root.name}/cnn-temporal-semantics/validate")
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "semantics_verified", report
    assert report["stage_identity"] == descriptor["stage_identity"]
    assert not report["feature_values_recomputed"] and not report["training_performed"]
    assert not report["cleanup_allowed"]
    assert (files(root), files(source), files(data)) == before
    assert client.get(f"/jobs/{root.name}").json() == public


@pytest.mark.parametrize("field,value", [("torch_threads", 4), ("torch", "different")])
def test_changed_producer_metadata_is_not_observer_permission(live_chain, field, value):  # noqa: F811
    client, root, source, data = live_chain
    feature_path = root / "cnn_temporal_features.npz"
    original = feature_path.read_bytes()
    stage_bytes = {path: path.read_bytes() for path in (root / "stages").glob("*.json")}
    before = files(root), files(source), files(data)
    with np.load(io.BytesIO(original), allow_pickle=False) as bundle:
        values = bundle["features"].copy()
        metadata = json.loads(bundle["metadata"].tobytes())
    metadata["descriptor"]["implementation"][field] = value
    changed = io.BytesIO()
    np.savez(changed, features=values,
             metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8))
    raw = changed.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        feature_path.write_bytes(raw)
        for path, content in stage_bytes.items():
            stage = json.loads(content)
            if stage["node_id"] == "cnn":
                stage["output_artifacts"]["features"]["checksum"] = "sha256:" + digest
                stage["artifact_integrity"]["features"].update(sha256=digest, size_bytes=len(raw))
            else:
                stage["inputs"]["features"]["checksum"] = "sha256:" + digest
            path.write_text(json.dumps(stage), encoding="utf-8")
        damaged = files(root), files(source), files(data)
        assert client.post(f"/jobs/{root.name}/cnn-temporal-artifacts/validate").json()["status"] == "files_verified"
        report = client.post(f"/jobs/{root.name}/cnn-temporal-semantics/validate").json()
        assert report["status"] == "invalid", report
        assert report["issues"][0]["code"] == "SEMANTICS_INVALID"
        assert (files(root), files(source), files(data)) == damaged
    finally:
        feature_path.write_bytes(original)
        for path, content in stage_bytes.items():
            path.write_bytes(content)
    assert (files(root), files(source), files(data)) == before
