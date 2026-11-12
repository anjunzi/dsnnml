"""Injected repository + disk fixtures, no production DB or training."""

import json
from copy import deepcopy

import pytest

from dsnnml.service.cnn_parallel_authority import (
    inspect_parallel_run_lineage,
    reconstruct_parallel_contexts,
)


def fixture(tmp_path, component="CNNFieldEncoder"):
    order = {"order_id": "order", "requested_delivery_format": "onnx", "delivery_options": {},
        "recipe_snapshot": {"nodes": [{"component": component, "parameters": {"hpo": {}}}]}}
    records = {}
    for name, source, attempt, status in (("root", "", 1, "failed"), ("child", "root", 2, "running")):
        run = {"job_id": name, "order_id": "order", "device": "cpu", "status": status,
            "attempt": attempt, "source_job_id": source, "root_job_id": "root", "delivery_options": {}}
        records[name] = {"run": run, "order": deepcopy(order)}
        directory = tmp_path / name
        directory.mkdir()
        (directory / "order.json").write_text(json.dumps(order), encoding="utf-8")
        (directory / "status.json").write_text(json.dumps(run), encoding="utf-8")
    class Repository:
        def get_run_with_order(self, name):
            return deepcopy(records.get(name))
    return Repository(), records


def test_lineage_evidence_is_read_only_and_rechecks(tmp_path):
    repository, records = fixture(tmp_path)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    result = inspect_parallel_run_lineage(repository, tmp_path, "child")
    assert [r["run"]["job_id"] for r in result["records"]] == ["child", "root"]
    assert result["resume_authorized"] is False
    result["recheck"]()
    records["root"]["run"]["status"] = "running"
    with pytest.raises(ValueError):
        result["recheck"]()
    assert {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")} == before


@pytest.mark.parametrize("fault", ["order", "attempt", "root", "disk", "cycle"])
def test_inconsistent_lineage_rejected(tmp_path, fault):
    repository, records = fixture(tmp_path)
    if fault == "order":
        records["root"]["order"]["order_id"] = "other"
    elif fault == "attempt":
        records["child"]["run"]["attempt"] = 4
    elif fault == "root":
        records["root"]["run"]["root_job_id"] = "other"
    elif fault == "cycle":
        records["root"]["run"]["source_job_id"] = "child"
    else:
        (tmp_path / "root/status.json").write_text("{}", encoding="utf-8")
    if fault != "disk":
        for name, record in records.items():
            (tmp_path / name / "order.json").write_text(json.dumps(record["order"]), encoding="utf-8")
            (tmp_path / name / "status.json").write_text(json.dumps(record["run"]), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_parallel_run_lineage(repository, tmp_path, "child")


def test_reconstruct_contexts_from_orders_and_reject_active_override(tmp_path):
    from tests.service.test_cnn_api import _dataset, _request

    repository, records = fixture(tmp_path)
    path = tmp_path / "data.npz"
    _dataset(path)
    order = {**_request(path), "order_id": "order", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {
        "search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 120, "seed": 9}
    for name, record in records.items():
        record["order"] = deepcopy(order)
        (tmp_path / name / "order.json").write_text(json.dumps(order), encoding="utf-8")
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    result = reconstruct_parallel_contexts(repository, tmp_path, "child")
    child, source = result["contexts"]["child"], result["contexts"]["root"]
    assert child.envelope.to_dict() == source.envelope.to_dict()
    assert child.runtime.metadata["resume_source_run_id"] == "root"
    assert source.runtime.metadata["resume_source_run_id"] == ""
    assert child.runtime.local_workspace() == (tmp_path / "child").resolve()
    assert result["resume_authorized"] is False
    reconstruct_parallel_contexts(repository, tmp_path, "child", active_context=child)
    child.envelope.parameters["epochs"] = 999
    with pytest.raises(ValueError, match="differs from service authority"):
        reconstruct_parallel_contexts(repository, tmp_path, "child", active_context=child)
    assert {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")} == before
