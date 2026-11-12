"""Order-derived contexts; all checks are read-only and do not train."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
from tests.service.test_anomaly_api import _request
from tests.service.test_cnn_parallel_authority import fixture


def prepared(tmp_path):
    repo, records = fixture(tmp_path, "TransformerAnomalyDetector")
    # Context reconstruction need not open training data.
    order = {**_request(tmp_path / "not-opened.npz"), "order_id": "order", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {
        "search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 30, "seed": 42}
    for name, record in records.items():
        record["order"] = deepcopy(order)
        (tmp_path / name / "order.json").write_text(json.dumps(order), encoding="utf-8")
    return repo, records


def test_authoritative_recipe_reconstructs_identical_fingerprints(tmp_path):
    repo, _ = prepared(tmp_path)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    result = reconstruct_anomaly_search_contexts(repo, tmp_path, "child")
    child, root = result["contexts"]["child"], result["contexts"]["root"]
    assert child.execution_fingerprint == root.execution_fingerprint
    assert child.envelope.to_dict() == root.envelope.to_dict()
    assert child.runtime.metadata["resume_source_run_id"] == "root"
    assert result["resume_authorized"] is False
    reconstruct_anomaly_search_contexts(repo, tmp_path, "child", active_context=child)
    reconstruct_anomaly_search_contexts(repo, tmp_path, "root", source_only=True)
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}


@pytest.mark.parametrize("fault", ["payload", "fingerprint", "request", "runtime", "inputs", "component"])
def test_active_context_override_rejected(tmp_path, fault):
    repo, _ = prepared(tmp_path)
    child = reconstruct_anomaly_search_contexts(repo, tmp_path, "child")["contexts"]["child"]
    changes = {"payload": {"parameters": {**child.parameters, "epochs": 99}}} if fault == "payload" else {
        "fingerprint": {"execution_fingerprint": "0" * 64}, "request": {"request_id": "other"},
        "runtime": {"runtime": replace(child.runtime, device="cuda")}, "inputs": {"inputs": {}},
        "component": {"component": "CNNFieldEncoder"}}[fault]
    with pytest.raises(ValueError, match="differs from service authority"):
        reconstruct_anomaly_search_contexts(repo, tmp_path, "child", active_context=replace(child, **changes))


def test_invalid_authoritative_candidate_plan_rejected(tmp_path):
    repo, records = prepared(tmp_path)
    for name, record in records.items():
        record["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["max_trials"] = 17
        (tmp_path / name / "order.json").write_text(json.dumps(record["order"]), encoding="utf-8")
    with pytest.raises(ValueError, match="max_trials"):
        reconstruct_anomaly_search_contexts(repo, tmp_path, "child")
