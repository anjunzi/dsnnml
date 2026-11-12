"""Tiny internal CPU execution only; public fresh admission remains closed."""

import copy
import json
from dataclasses import replace

import pytest
import torch

from dsnnml.service.cnn_temporal_execution import RUNTIME, run_cnn_temporal_graph
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_cnn_temporal_execution import inline
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case

TRAINING = {"epochs": 1, "batch_size": 2, "lr": .001, "seed": 31,
            "hidden_dims": [4], "dropout": 0.0}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU only"))


def test_fresh_order_runtime_delivery_and_strict_resume(case, monkeypatch):
    raw = recipe(case["parent"].name, case["expected_source_identity"], case["parameters"])
    raw["nodes"][1]["parameters"] = copy.deepcopy(TRAINING)
    raw["metadata"]["cnn_temporal_execution"] = {"extraction_batch_size": 2, "evaluation_batch_size": 2}
    parent_before = files(case["parent"])
    original = case["workspace"]
    result = run_cnn_temporal_graph(original, raw, case["artifact"], backend=inline(), fresh_order_id="order-a")
    assert result.output_result.outputs["summary"]["sample_count"] == 3
    runtime = json.loads((original / RUNTIME).read_text(encoding="utf-8"))
    assert runtime["initialization"] == {"policy": "fresh", "order_id": "order-a"}
    manifests = list((original / "cnn_temporal_training").glob("*-resume.json"))
    checkpoint = json.loads(manifests[0].read_text(encoding="utf-8"))
    state = torch.load(manifests[0].parent / checkpoint["checkpoint_file"], map_location="cpu", weights_only=True)
    assert state["training"]["context"]["initialization"] == runtime["initialization"]
    original_files = files(original)

    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("completed retry must not train"))
    target = original.parent / "same-order-retry"
    target.mkdir()
    retried = run_cnn_temporal_graph(target, raw, case["artifact"], backend=inline(),
                                    fresh_order_id="order-a", resume_source_run_id=original.name)
    assert retried.output_result.outputs["summary"]["sample_count"] == 3
    assert files(original) == original_files

    other = original.parent / "other-order"
    other.mkdir()
    with pytest.raises(ValueError, match="different immutable runtime contract"):
        run_cnn_temporal_graph(other, raw, case["artifact"], backend=inline(),
                               fresh_order_id="order-b", resume_source_run_id=original.name)
    assert list(other.iterdir()) == []
    # A serialized worker cannot strip the order and downgrade to runtime_policy.
    delegate = inline()

    class StrippedOrderBackend:
        kind = delegate.kind

        def execute(self, request, **kwargs):
            metadata = dict(request.runtime.metadata)
            metadata.pop("fresh_order_id")
            return delegate.execute(replace(request, runtime=replace(request.runtime, metadata=metadata)), **kwargs)

    stripped = original.parent / "stripped-order"
    stripped.mkdir()
    with pytest.raises(NodeExecutionError, match="pinned runtime"):
        run_cnn_temporal_graph(stripped, raw, case["artifact"], backend=StrippedOrderBackend(),
                               fresh_order_id="order-a")
    assert not (stripped / "cnn_temporal_training").exists()
    # Even a direct internal training invocation cannot load another order's state.
    args = {**case, "workspace": other, "training": TRAINING, "fresh_order_id": "order-b",
            "resume_from_run": original.name}
    with pytest.raises(ValueError, match="execution_fingerprint_mismatch"):
        run_cnn_temporal_training(**args)
    assert files(original) == original_files
    assert files(case["parent"]) == parent_before
