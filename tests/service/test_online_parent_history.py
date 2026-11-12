"""Synthetic service records test bounded lineage; real training is covered by HTTP."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_parent_history import inspect_history, verify_history
from tests.service.test_cnn_sample_provenance import manifest
from tests.service.test_online_candidate_review import evidence_inputs


def service(tmp_path):
    orders = {}
    for name in ("root", "child"):
        folder = tmp_path / name
        (folder / "cnn").mkdir(parents=True)
        (folder / "onnx").mkdir()
        (folder / "cnn/cnn_field.pt").write_bytes((name + "-native").encode())
        (folder / "onnx/blackbox_step.onnx").write_bytes((name + "-model").encode())
        parameters = {}
        if name == "child":
            parameters["incremental"] = {"parent_job_id": "root",
                "checkpoint_sha256": hashlib.sha256(b"root-native").hexdigest(),
                "model_sha256": hashlib.sha256(b"root-model").hexdigest()}
        orders[name] = {"initialization_policy": "fresh", "recipe_snapshot": {"nodes": [
            {"node_id": "cnn", "component": "CNNFieldEncoder", "parameters": parameters}]},
            "data_bindings": {"cnn.training_data": {"metadata": {"sample_provenance": manifest(name)}}}}
        (folder / "order.json").write_text(json.dumps(orders[name]), encoding="utf-8")
    manager = SimpleNamespace(get=lambda name: {"job_id": name, "status": "succeeded"},
        order_path=lambda name: tmp_path / name / "order.json",
        model_path=lambda name: tmp_path / name / "onnx/blackbox_step.onnx",
        require_order_snapshot=lambda name: copy.deepcopy(orders[name]),
        joint_parent_authority_guard=lambda parent: lambda **kw: None)
    return manager, orders


def inspect(manager):
    _, _, candidate, window, namespace = evidence_inputs()
    return inspect_history(manager, "child", candidate, window, namespace)


@pytest.mark.parametrize("root_policy", ["fresh", "runtime_policy"])
def test_pinned_two_generation_history_is_declarations_not_dataset_attestation(tmp_path, root_policy):
    manager, orders = service(tmp_path)
    orders["root"]["initialization_policy"] = root_policy
    manager.order_path("root").write_text(json.dumps(orders["root"]), encoding="utf-8")
    report = inspect(manager)
    assert report["complete_declared_history"]
    assert [row["snapshot"]["job_id"] for row in report["entries"]] == ["child", "root"]
    assert not report["raw_data_provenance_verified"] and not report["ancestor_dataset_bytes_reopened"]
    assert report["source_bytes"] > 0
    verify_history(manager, report)


@pytest.mark.parametrize("fault", ["missing_manifest", "imported_root", "pin", "cycle", "depth", "budget", "leak", "disk_mismatch"])
def test_missing_or_contradictory_history_is_not_complete(tmp_path, monkeypatch, fault):
    manager, orders = service(tmp_path)
    root = orders["root"]
    if fault == "missing_manifest":
        root["data_bindings"]["cnn.training_data"]["metadata"].clear()
    elif fault == "imported_root":
        root["initialization_policy"] = "import_onnx"
    elif fault == "pin":
        orders["child"]["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]["model_sha256"] = "0" * 64
    elif fault == "cycle":
        root["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"] = {"parent_job_id": "child"}
    elif fault == "depth":
        monkeypatch.setattr("dsnnml.service.online_parent_history.MAX_DEPTH", 1)
    elif fault == "budget":
        monkeypatch.setattr("dsnnml.service.online_parent_history.MAX_SOURCE_BYTES", 1)
    elif fault == "leak":
        root["data_bindings"]["cnn.training_data"]["metadata"]["sample_provenance"]["splits"]["test"]["group_ids"][0] = "candidatetrain"
    for name, value in orders.items():
        manager.order_path(name).write_text(json.dumps(value), encoding="utf-8")
    if fault == "disk_mismatch":
        root["unmatched"] = True
    if fault in ("missing_manifest", "imported_root"):
        assert not inspect(manager)["complete_declared_history"]
    else:
        with pytest.raises((ValueError, CandidateParentError)):
            inspect(manager)


def test_change_after_history_read_is_rejected(tmp_path):
    manager, _ = service(tmp_path)
    report = inspect(manager)
    manager.model_path("root").write_bytes(b"changed")
    with pytest.raises(CandidateParentError) as error:
        verify_history(manager, report)
    assert error.value.code == "ONLINE_HISTORY_CHANGED"


def test_invalid_ancestor_id_is_rejected_before_resolving_ancestor_path(tmp_path):
    manager, orders = service(tmp_path)
    orders["child"]["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]["parent_job_id"] = "../outside"
    manager.order_path("child").write_text(json.dumps(orders["child"]), encoding="utf-8")
    with pytest.raises(CandidateParentError) as error:
        inspect(manager)
    assert error.value.code == "ONLINE_HISTORY_INVALID"


def test_disappearing_ancestor_during_final_guard_has_sanitized_domain_error(tmp_path):
    manager, _ = service(tmp_path)
    report = inspect(manager)
    manager.model_path("root").unlink()
    with pytest.raises(CandidateParentError) as error:
        verify_history(manager, report)
    assert error.value.code == "ONLINE_HISTORY_SOURCE_UNAVAILABLE"
    assert str(tmp_path) not in error.value.message_zh


def test_saved_order_change_during_final_guard_is_a_domain_rejection(tmp_path):
    manager, orders = service(tmp_path)
    report = inspect(manager)
    orders["root"]["changed"] = True
    with pytest.raises(CandidateParentError) as error:
        verify_history(manager, report)
    assert error.value.code == "ONLINE_HISTORY_CHANGED"
