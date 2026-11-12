"""Read-only lineage/pointer snapshots, not checkpoint tensors or retry dispatch."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dsnnml.service.checkpoint_integrity import checkpoint_identity
from dsnnml.service.cnn_control_authority import (
    reconstruct_control_attempt,
    reconstruct_failed_control_request,
)
from dsnnml.service.cnn_execution import _resume_payload
from dsnnml.service.node_runner import NodeRuntimeResources
from tests.service.test_cnn_control_authority import prepared


def lineage(tmp_path):
    _, record, plan, save = prepared(tmp_path)
    record["run"]["status"] = "failed"
    save()
    records = {"root": record}
    repo = SimpleNamespace(get_run_with_order=lambda identifier: deepcopy(records.get(identifier)))
    original = reconstruct_failed_control_request(repo, tmp_path, "root", plan)["request"]
    stem, identity = checkpoint_identity(original.envelope.component, original.envelope.node_id,
        original.envelope.execution_fingerprint)
    def add(identifier, parent, attempt, status):
        records[identifier] = {"order": deepcopy(record["order"]), "run": {**record["run"],
            "job_id": identifier, "root_job_id": "root", "source_job_id": parent,
            "attempt": attempt, "status": status}}
        persist(identifier)
    def persist(identifier):
        workspace = tmp_path / identifier
        workspace.mkdir(exist_ok=True)
        for key in ("order", "run"):
            (workspace / ("order.json" if key == "order" else "status.json")).write_text(json.dumps(records[identifier][key]))
        checkpoint = workspace / "checkpoints/in_progress"
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / (stem + "-resume.json")).write_text(json.dumps({**identity, "completed_epoch": 2}))
    persist("root")
    add("child", "root", 2, "running")
    return repo, records, plan, add, persist, stem


def test_multi_generation_request_preserves_original_fingerprint_and_pins_direct_parent(tmp_path):
    repo, records, plan, add, persist, stem = lineage(tmp_path)
    first = reconstruct_control_attempt(repo, tmp_path, "child", plan)
    records["child"]["run"]["status"] = "failed"
    persist("child")
    add("third", "child", 3, "running")
    third = reconstruct_control_attempt(repo, tmp_path, "third", plan)
    request = third["request"]
    assert request.envelope == first["request"].envelope
    assert request.runtime.run_id == "third"
    assert request.runtime.metadata["control_origin_run_id"] == "root"
    assert request.runtime.metadata["resume_source_run_id"] == "child"
    pointer = tmp_path / "child/checkpoints/in_progress" / (stem + "-resume.json")
    assert request.runtime.metadata["control_source_manifest_sha256"] == hashlib.sha256(pointer.read_bytes()).hexdigest()
    assert third["training_ready"] is False
    third["recheck"]()


@pytest.mark.parametrize("fault", ["parent_status", "attempt", "origin", "disk", "pointer", "cycle", "request"])
def test_bad_or_changed_lineage_never_reconstructs_dispatch_authority(tmp_path, fault):
    repo, records, plan, _, persist, stem = lineage(tmp_path)
    observed = reconstruct_control_attempt(repo, tmp_path, "child", plan)
    if fault == "parent_status":
        records["root"]["run"]["status"] = "running"
        persist("root")
    elif fault in {"attempt", "origin", "cycle"}:
        key, value = {"attempt": ("attempt", 3), "origin": ("root_job_id", "other"),
            "cycle": ("source_job_id", "child")}[fault]
        records["child"]["run"][key] = value
        persist("child")
    elif fault == "disk":
        (tmp_path / "child/order.json").write_text("{}")
    elif fault == "pointer":
        (tmp_path / "root/checkpoints/in_progress" / (stem + "-resume.json")).write_text("{}")
    else:
        observed["request"].runtime.metadata["resume_source_run_id"] = "other"
    with pytest.raises(ValueError):
        observed["recheck"]()


@pytest.mark.parametrize("changed_during_load", [False, True])
def test_pinned_source_pointer_checked_before_and_after_loading(tmp_path, changed_during_load):
    parent = tmp_path / "parent/checkpoints/in_progress"
    parent.mkdir(parents=True)
    pointer = parent / "test-resume.json"
    pointer.write_bytes(b"original")
    root = tmp_path / "child/checkpoints/in_progress"
    root.mkdir(parents=True)
    runtime = NodeRuntimeResources.from_local_workspace("child", tmp_path / "child", device="cpu",
        metadata={"resume_source_run_id": "parent", "control_source_manifest_sha256": hashlib.sha256(b"original").hexdigest()})
    def load(path):
        if path == root:
            return None, "manifest_not_found"
        if not changed_during_load:
            pytest.fail("changed source must be rejected before load")
        pointer.write_bytes(b"changed")
        return {}, "restored"  # parser probe only, not a valid training payload
    store = SimpleNamespace(root=root, manifest_path=root / pointer.name, load=load)
    if not changed_during_load:
        pointer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="pointer changed"):
        _resume_payload(store, runtime, strict_source=True)
