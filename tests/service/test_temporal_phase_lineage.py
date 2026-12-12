"""Full recorded ancestry must retain unstarted and trained phase evidence."""

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import completed_phase_retry


def test_failed_root_and_trained_child_are_observed_and_rechecked_together(tmp_path):
    jobs, _, _, _ = completed_phase_retry(tmp_path)
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    assert [record["run"]["job_id"] for record in guard["records"]] == ["pending-child", "source"]
    # The failed root has no invented epoch=0 checkpoint.
    assert [report["run_id"] for report in guard["ordinary_recovery"]["temporal_training"]] == ["pending-child"]
    guard["recheck"]()
    assert all(snapshot(jobs / name) == files for name, files in before.items())
    paths = [next((jobs / "source/stages").glob("*.json")),
             next((jobs / "pending-child/checkpoints/in_progress").glob("*-resume.json"))]
    for path in paths:
        saved = path.read_bytes()
        try:
            path.write_bytes(saved + b" ")
            changed = {name: snapshot(jobs / name) for name in before}
            with pytest.raises(RecoveryStopUnverifiedError):
                guard["recheck"]()
            assert all(snapshot(jobs / name) == files for name, files in changed.items())
        finally:
            path.write_bytes(saved)  # Only this new synthetic boundary fault.


def test_mixed_ancestry_registers_and_actually_resumes_without_retraining(tmp_path):
    import hashlib
    import json
    from dataclasses import replace

    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD, context_for
    from dsnnml.service.stage_manifest import StageManifestStore
    from tests.service.test_s3_temporal_lineage import pending
    from tests.service.test_temporal_pretraining_execution import execute

    jobs, _, _, _ = completed_phase_retry(tmp_path)
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    preserved = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    evidence = guard["ordinary_recovery"]
    proposal = pending(order, evidence["temporal_pod_stages"][0], evidence["temporal_training"][0])
    body = json.dumps({"source_job_id": "pending-child", "reason": "synthetic"}, sort_keys=True, separators=(",", ":"))
    proposal.update(job_id="third", source_job_id="pending-child", attempt=3,
                    retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest())
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=evidence)
    assert not replayed and registered["root_job_id"] == "source"
    authority.require_dispatch(repository, "third")
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, "third", order, "thread")
    try:
        (jobs / "third").mkdir()
        context = context_for(order, jobs, "third", source_claim=registered[TRAINING_FIELD])
        context = replace(context, runtime=replace(context.runtime, metadata={
            **context.runtime.metadata, "resume_source_run_id": "pending-child",
            "ordinary_launch_token": token, "executor": "node_process"}))
        store = StageManifestStore(jobs / "third/stages", restore_sources=[("pending-child", jobs / "pending-child/stages")])
        pod = store.restore(context)
        assert pod is not None
        assert repository.get_run("third")[authority.FIELD]["temporal_import"]["state"] == "completed"
        network = context_for(order, jobs, "third", component="LSTMBlackbox",
            upstream=pod.output_artifacts["coefficients"], source_claim=registered[TRAINING_FIELD])
        network = replace(network, runtime=replace(network.runtime, metadata={**network.runtime.metadata,
            "resume_source_run_id": "pending-child", "ordinary_launch_token": token, "executor": "node_process"}))
        result = execute(network, store)
        progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
        assert progress["resumed_from_epoch"] == 2 and progress["resume_source_job_id"] == "pending-child"
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("third"), "status": "failed"})
    final = authority.prepare_recovery(repository, "third", order)
    assert [r["run"]["job_id"] for r in final["records"]] == ["third", "pending-child", "source"]
    assert [r["run_id"] for r in final["ordinary_recovery"]["temporal_training"]] == ["third", "pending-child"]
    final["recheck"]()
    assert all(snapshot(jobs / name) == files for name, files in preserved.items())


@pytest.fixture(scope="module")
def mixed_source(tmp_path_factory):
    jobs, _, _, _ = completed_phase_retry(tmp_path_factory.mktemp("mixed-phase-source"))
    repository = ProductionOrderRepository(jobs)
    return jobs, repository, repository.get_run_with_order("source")["order"]


def mixed_proposal(order, evidence, run_id):
    import hashlib
    import json

    from tests.service.test_s3_temporal_lineage import pending

    proposal = pending(order, evidence["temporal_pod_stages"][0], evidence["temporal_training"][0])
    body = json.dumps({"source_job_id": "pending-child", "reason": "synthetic"}, sort_keys=True, separators=(",", ":"))
    proposal.update(job_id=run_id, source_job_id="pending-child", attempt=3,
                    retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest())
    return proposal


@pytest.mark.parametrize("fault", ["missing_phase", "missing_ancestor", "fake_checkpoint", "fake_pod",
    "phase_digest", "phase_binding", "phase_request", "phase_grant", "phase_source", "phase_extra",
    "child_phase_claim", "wrong_attempt", "oldest_changed"])
def test_mixed_registration_rejects_incomplete_or_conflicting_phase_evidence(mixed_source, fault):
    from copy import deepcopy

    jobs, repository, order = mixed_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    evidence = deepcopy(guard["ordinary_recovery"])
    proposal = mixed_proposal(order, evidence, "reject-mixed-" + fault)
    records = deepcopy(guard["records"])
    phase = evidence["temporal_pretraining_ancestor"]
    original_root = repository.get_run("source")
    if fault == "missing_phase":
        evidence.pop("temporal_pretraining_ancestor")
    elif fault == "missing_ancestor":
        records.pop()
    elif fault == "fake_checkpoint":
        evidence["temporal_training"].append({**evidence["temporal_training"][0], "run_id": "source", "completed_epoch": 0})
    elif fault == "fake_pod":
        evidence["temporal_pod_stages"].append({**evidence["temporal_pod_stages"][0], "source_job_id": "source"})
    elif fault == "child_phase_claim":
        proposal["s3_temporal_pretraining_claim"] = deepcopy(phase)
    elif fault == "wrong_attempt":
        proposal["attempt"] = 2
    elif fault == "oldest_changed":
        pass  # Apply the shared-source fault inside the restoration boundary below.
    else:
        key, value = {"phase_digest": ("manifest_sha256", "0" * 64),
            "phase_binding": ("authority_binding", "0" * 64), "phase_request": ("request_sha256", "0" * 64),
            "phase_grant": ("recovery_authorized", True), "phase_source": ("source_job_id", "pending-child"),
            "phase_extra": ("unproved", True)}[fault]
        phase[key] = value
    try:
        if fault == "oldest_changed":
            repository.upsert_run({**original_root, "status": "running"})
        before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
        with pytest.raises(ValueError):
            repository.reserve_retry(source=records[0], initial_run=proposal,
                authority_observations=tuple(records[1:]), ordinary_recovery=evidence)
        assert repository.get_run(proposal["job_id"]) is None
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if fault == "oldest_changed":
            repository.upsert_run(original_root)


@pytest.mark.parametrize("fault", ["root_manifest", "root_progress", "root_status", "child_checkpoint", "child_pod"])
def test_queued_mixed_recovery_rechecks_both_phase_sources(mixed_source, fault):
    import json

    jobs, repository, order = mixed_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = mixed_proposal(order, guard["ordinary_recovery"], "queue-mixed-" + fault)
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    original_root = repository.get_run("source")
    root_manifest = next((jobs / "source/stages").glob("*.json"))
    pointer = (next((jobs / "pending-child/checkpoints/in_progress").glob("*-resume.json"))
               if fault == "child_checkpoint" else next(path for path in (jobs / "pending-child/stages").glob("*.json")
                    if json.loads(path.read_text("utf-8"))["component"] == "PODReducer") if fault == "child_pod"
               else root_manifest)
    old = pointer.read_bytes()
    residue = jobs / "source/checkpoints/in_progress/unexplained.tmp"
    try:
        if fault == "root_status":
            repository.upsert_run({**original_root, "status": "running"})
        elif fault == "root_progress":
            residue.parent.mkdir(parents=True, exist_ok=True)
            residue.write_bytes(b"synthetic unexplained root progress")
        else:
            pointer.write_bytes(old + b" ")
        changed = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered
        assert not (jobs / registered["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in changed.items())
    finally:
        if fault == "root_status":
            repository.upsert_run(original_root)
        elif fault == "root_progress":
            residue.unlink()  # Remove only this test's new synthetic boundary fault.
        else:
            pointer.write_bytes(old)
