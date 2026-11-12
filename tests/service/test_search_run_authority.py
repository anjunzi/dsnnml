"""Shared authoritative chain contract; injected repository, no training."""

import json
from copy import deepcopy

import pytest

from dsnnml.service.search_run_authority import inspect_search_run_lineage
from tests.service.test_cnn_parallel_authority import fixture


def save(tmp_path, records):
    for name, record in records.items():
        (tmp_path / name / "order.json").write_text(json.dumps(record["order"]), encoding="utf-8")
        (tmp_path / name / "status.json").write_text(json.dumps(record["run"]), encoding="utf-8")


def test_transformer_lineage_source_preview_and_execution_observation(tmp_path):
    repo, records = fixture(tmp_path, "TransformerAnomalyDetector")
    evidence = inspect_search_run_lineage(repo, tmp_path, "child", component="TransformerAnomalyDetector")
    assert len(evidence["records"]) == 2 and evidence["resume_authorized"] is False
    root = inspect_search_run_lineage(repo, tmp_path, "root", component="TransformerAnomalyDetector", source_only=True)
    assert len(root["records"]) == 1
    evidence["records"][0]["run"]["status"] = "mutated return only"
    evidence["recheck"]()
    records["root"]["run"]["status"] = "completed"
    save(tmp_path, records)
    with pytest.raises(ValueError):
        evidence["recheck"]()


@pytest.mark.parametrize("fault", ["cycle", "root", "attempt", "order", "device", "component", "running_source",
    "pending_child", "delivery", "snapshot", "missing", "no_hpo"])
def test_transformer_chain_rejects_inconsistent_authority(tmp_path, fault):
    repo, records = fixture(tmp_path, "TransformerAnomalyDetector")
    if fault == "cycle":
        records["root"]["run"]["source_job_id"] = "child"
    elif fault == "root":
        records["child"]["run"]["root_job_id"] = "other"
    elif fault == "attempt":
        records["child"]["run"]["attempt"] = 5
    elif fault == "order":
        records["root"]["order"]["order_id"] = "other"
    elif fault == "device":
        records["root"]["run"]["device"] = "cuda"
    elif fault == "component":
        records["root"]["order"]["recipe_snapshot"]["nodes"][0]["component"] = "CNNFieldEncoder"
    elif fault == "running_source":
        records["root"]["run"]["status"] = "running"
    elif fault == "pending_child":
        records["child"]["run"]["status"] = "pending"
    elif fault == "delivery":
        records["root"]["order"]["requested_delivery_format"] = "bundle"
    elif fault == "missing":
        del records["root"]
    elif fault == "no_hpo":
        records["root"]["order"]["recipe_snapshot"]["nodes"][0]["parameters"].pop("hpo")
    save(tmp_path, records)
    if fault == "snapshot":
        (tmp_path / "root/status.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_search_run_lineage(repo, tmp_path, "child", component="TransformerAnomalyDetector")


@pytest.mark.parametrize("length", [32, 33])
def test_source_chain_bound(tmp_path, length):
    repo, records = fixture(tmp_path, "TransformerAnomalyDetector")
    template = deepcopy(records["root"])
    records.clear()
    for number in range(length):
        name = f"run-{number}"
        item = deepcopy(template)
        item["run"].update(job_id=name, source_job_id=f"run-{number-1}" if number else "",
                           root_job_id="run-0", attempt=number+1)
        records[name] = item
        (tmp_path / name).mkdir()
    save(tmp_path, records)
    if length == 32:
        result = inspect_search_run_lineage(repo, tmp_path, "run-31", component="TransformerAnomalyDetector", source_only=True)
        assert len(result["records"]) == 32
    else:
        with pytest.raises(ValueError, match="cyclic"):
            inspect_search_run_lineage(repo, tmp_path, "run-32", component="TransformerAnomalyDetector", source_only=True)
