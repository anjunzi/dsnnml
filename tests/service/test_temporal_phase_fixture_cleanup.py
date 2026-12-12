"""Synthetic phase faults must settle ownership and restore shared sources."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service import s3_temporal_recovery as recovery
from tests.service import test_temporal_lineage_batch as batch
from tests.service import test_temporal_phase_lineage as lineage
from tests.service import test_temporal_repeated_phase_training as trained
from tests.service import test_temporal_repeated_pretraining as untrained


def repository_for():
    records = {name: {"job_id": name, "status": "failed"} for name in ("source", "pending-child", "trained")}
    repository = SimpleNamespace(get_run=lambda name: deepcopy(records[name]),
        upsert_run=lambda value: records.update({value["job_id"]: deepcopy(value)}),
        reserve_retry=lambda **kwargs: (deepcopy(kwargs["initial_run"]), False))
    return repository, records


@pytest.mark.parametrize("window", ["lineage_registration", "trained_registration", "trained_queue_status",
                                     "trained_queue_manifest", "untrained_manifest", "untrained_checkpoint",
                                     "untrained_lstm_artifact"])
def test_phase_fixture_restores_source_when_post_mutation_snapshot_fails(tmp_path, monkeypatch, window):
    jobs = tmp_path / "jobs"
    pointer = jobs / "source/stages/pod.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b"original synthetic manifest")
    repository, records = repository_for()
    original = deepcopy(records)
    guard = {"records": [{"run": {"job_id": "pending-child"}}],
             "ordinary_recovery": {"temporal_pretraining_ancestor": {}}, "recheck": lambda: None}
    monkeypatch.setattr(authority, "prepare_recovery", lambda *args: deepcopy(guard))
    proposal = {"job_id": "synthetic-next"}
    monkeypatch.setattr(lineage, "mixed_proposal", lambda *args: deepcopy(proposal))
    monkeypatch.setattr(trained, "retry_proposal", lambda *args: deepcopy(proposal))
    monkeypatch.setattr(untrained, "reserve_next", lambda *args: deepcopy(proposal))
    error = OSError("synthetic source snapshot read failure")
    owner = lineage if window.startswith("lineage") else trained if window.startswith("trained") else untrained
    mutated = []

    def snapshot(path):
        mutated.append(records != original or pointer.read_bytes() != b"original synthetic manifest"
                       or len(list(jobs.rglob("*.pt"))) > 0)
        assert mutated[-1], "failure must occur after the deliberate mutation"
        raise error

    monkeypatch.setattr(owner, "snapshot", snapshot)
    with pytest.raises(OSError) as caught:
        if window == "lineage_registration":
            lineage.test_mixed_registration_rejects_incomplete_or_conflicting_phase_evidence(
                (jobs, repository, {}), "oldest_changed")
        elif window == "trained_registration":
            trained.test_mixed_registration_rejects_incomplete_phase_partition(
                ({}, jobs, repository, "trained"), "stale_middle")
        elif window.startswith("trained_queue"):
            trained.test_mixed_queue_rechecks_both_failed_phases_and_trained_source(
                ({}, jobs, repository, "trained"), "root_running" if window.endswith("status") else "root_manifest")
        else:
            untrained.test_repeated_failure_queue_rechecks_every_unstarted_ancestor(
                ({}, jobs, repository), "source", window[len("untrained_"):])
    assert caught.value is error and mutated == [True]
    assert records == original
    assert pointer.read_bytes() == b"original synthetic manifest"
    assert not list(jobs.rglob("*.pt"))


def test_mixed_retry_fixture_settles_owner_when_context_construction_fails(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    repository, records = repository_for()
    repository.get_run_with_order = lambda name: {"order": {}}
    monkeypatch.setattr(lineage, "completed_phase_retry", lambda path: (jobs, None, None, None))
    monkeypatch.setattr(lineage, "ProductionOrderRepository", lambda path: repository)
    monkeypatch.setattr(lineage, "snapshot", lambda path: {})
    guard = {"records": [{"run": {"job_id": "pending-child"}}],
             "ordinary_recovery": {"temporal_pod_stages": [{}], "temporal_training": [{}]}}
    monkeypatch.setattr(authority, "prepare_recovery", lambda *args: guard)
    from tests.service import test_s3_temporal_lineage as source

    monkeypatch.setattr(source, "pending", lambda *args: {"root_job_id": "source", recovery.TRAINING_FIELD: {}})
    monkeypatch.setattr(authority, "require_dispatch", lambda *args: None)
    token, returned = object(), []
    monkeypatch.setattr(authority, "begin", lambda *args: token)
    monkeypatch.setattr(authority, "returned", lambda value: returned.append(value))
    error = RuntimeError("synthetic mixed retry context failure")

    def context(*args, **kwargs):
        assert records["third"]["status"] == "running"
        raise error

    monkeypatch.setattr(recovery, "context_for", context)
    with pytest.raises(RuntimeError) as caught:
        lineage.test_mixed_ancestry_registers_and_actually_resumes_without_retraining(tmp_path)
    assert caught.value is error
    assert returned == [token]
    assert records["third"]["status"] == "failed"
    assert authority.FIELD not in records["third"]  # The fixture does not fabricate child-stop records.


def test_batch_pod_fault_targets_pod_even_when_network_is_enumerated_first(tmp_path, monkeypatch):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError

    jobs = tmp_path / "jobs"
    stages = jobs / "source/stages"
    stages.mkdir(parents=True)
    pod, network = stages / "pod.json", stages / "network.json"
    pod.write_text(json.dumps({"component": "PODReducer", "node_id": "pod"}), encoding="utf-8")
    network.write_text(json.dumps({"component": "LSTMBlackbox", "node_id": "network"}), encoding="utf-8")
    pointer = jobs / "source/checkpoints/in_progress/synthetic-resume.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b"{}")
    before = {p: p.read_bytes() for p in (pod, network, pointer)}
    repository, _ = repository_for()
    original_glob = Path.glob

    def glob(path, pattern):
        return iter([network, pod]) if path == stages and pattern == "*.json" else original_glob(path, pattern)

    def recheck():
        assert network.read_bytes() == before[network], "fault must not change LSTM instead of POD"
        assert pod.read_bytes() == before[pod] + b" "
        raise RecoveryStopUnverifiedError("synthetic selected POD refusal")

    monkeypatch.setattr(Path, "glob", glob)
    monkeypatch.setattr(authority, "prepare_recovery", lambda *args: {"recheck": recheck})
    batch.test_same_admission_recheck_still_refuses_changed_ancestor(({}, jobs, repository), monkeypatch, "pod")
    assert all(path.read_bytes() == value for path, value in before.items())
