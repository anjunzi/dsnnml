"""Completed-stage lineage seam; structural records are NOT stop receipts."""

import json
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest

from tests.service.test_s3_rbf_stage import completed, destination, snapshot


def lineage(tmp_path):
    from dsnnml.service.s3_rbf_recovery import FIELD, prepare

    order, root, context, _ = completed(tmp_path)
    first = prepare(order, root.parent, "source")
    middle, retry, store = destination(root, context, first)
    store.restore(retry)
    second = prepare(order, root.parent, "retry")
    final, again, store = destination(middle, context, second, source="retry", name="third")
    store.restore(again)
    records = []
    for attempt, name, parent, claim in ((3, "third", "retry", second), (2, "retry", "source", first),
                                         (1, "source", None, None)):
        run = dict(job_id=name, order_id=order["order_id"], status="failed", root_job_id="source",
                   attempt=attempt, source_job_id=parent, device="cpu", execution_mode="thread")
        if claim is not None:
            run[FIELD] = claim
        records.append({"run": run, "order": deepcopy(order)})
    return order, root.parent, records


def test_three_complete_generations_bind_every_direct_claim_without_stop_grant(tmp_path):
    from dsnnml.service.s3_rbf_recovery import prepare_lineage

    order, jobs, records = lineage(tmp_path)
    before = snapshot(jobs)
    proof = prepare_lineage(order, jobs, records)
    assert proof["recovery_authorized"] is False
    assert [entry["source_job_id"] for entry in proof["stages"]] == ["third", "retry", "source"]
    assert {entry["model"]["artifact_id"] for entry in proof["stages"]} == {"source:lifter:dense_field"}
    assert snapshot(jobs) == before


def test_root_observation_accepts_existing_empty_source_representation(tmp_path):
    from dsnnml.service.s3_rbf_recovery import prepare_lineage

    order, root, _, _ = completed(tmp_path)
    # JobManager._build_submission_info persists the root as an empty string.
    record = {"order": order, "run": dict(job_id="source", order_id=order["order_id"], status="failed",
        source_job_id="", root_job_id="source", attempt=1, device="cpu", execution_mode="thread")}
    before = snapshot(root)
    assert prepare_lineage(order, root.parent, [record])["recovery_authorized"] is False
    assert snapshot(root) == before
    record["run"]["source_job_id"] = False
    with pytest.raises(ValueError):
        prepare_lineage(order, root.parent, [record])


@pytest.fixture(scope="module")
def completed_chain(tmp_path_factory):
    return lineage(tmp_path_factory.mktemp("rbf-chain"))


@pytest.mark.parametrize("fault", ["missing_parent", "duplicate", "reordered", "wrong_root", "bool_attempt",
    "order", "status", "device", "mode", "parent", "missing_claim", "root_claim", "claim_extra", "claim_type"])
def test_lineage_rejects_invalid_run_observations(completed_chain, fault):
    from dsnnml.service.s3_rbf_recovery import FIELD, prepare_lineage

    order, jobs, saved = completed_chain
    records = deepcopy(saved)
    run = records[0]["run"]
    if fault == "missing_parent":
        records.pop(1)
    elif fault == "duplicate":
        records[1] = records[0]
    elif fault == "reordered":
        records.reverse()
    elif fault == "wrong_root":
        run["root_job_id"] = "other"
    elif fault == "bool_attempt":
        records[-1]["run"]["attempt"] = True
    elif fault == "order":
        records[0]["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = .4
    elif fault in {"status", "device", "mode", "parent"}:
        key, value = {"status": ("status", "running"), "device": ("device", "cuda:0"),
                      "mode": ("execution_mode", "process"), "parent": ("source_job_id", "source")}[fault]
        run[key] = value
    elif fault == "missing_claim":
        run.pop(FIELD)
    elif fault == "root_claim":
        records[-1]["run"][FIELD] = deepcopy(run[FIELD])
    elif fault == "claim_extra":
        run[FIELD]["unreviewed"] = True
    else:
        run[FIELD]["model"]["checksum"] = 1
    before = snapshot(jobs)
    with pytest.raises(ValueError):
        prepare_lineage(order, jobs, records)
    assert snapshot(jobs) == before


def repository_invocation(tmp_path, claim=None):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_rbf_recovery import FIELD

    # A NEW synthetic invocation journal, not an existing Run's backfilled
    # stop receipt. No model execution or recovery permission is asserted.
    order = {"order_id": "synthetic-journal", "s3_input_binding": {"contract": "internal-stage-test-only"},
             "recipe_snapshot": {"nodes": [{"node_id": "lifter", "component": "RBFLifter"}]}}
    run = dict(job_id="retry", order_id=order["order_id"], status="pending", source_job_id="source",
               root_job_id="source", attempt=2, device="cpu", execution_mode="thread", delivery_options={})
    if claim is not None:
        run[FIELD] = deepcopy(claim)
    repository = ProductionOrderRepository(tmp_path / "jobs")
    repository.reserve(order=order, job_id="retry", initial_run=run, request_fingerprint="internal-journal-test",
                       idempotency_key=None)
    repository.upsert_run({**run, "status": "running"})
    return repository, order


def test_rbf_invocation_cannot_start_without_its_admitted_stage_claim(tmp_path):
    from dsnnml.service import ordinary_process_authority as authority

    repository, order = repository_invocation(tmp_path)
    before = repository.get_run("retry")
    with pytest.raises(ValueError):
        authority.begin(repository, "retry", order, "thread")
    assert repository.get_run("retry") == before


def test_status_writer_cannot_introduce_rbf_stage_evidence(tmp_path):
    from dsnnml.service.s3_rbf_recovery import FIELD

    repository, _ = repository_invocation(tmp_path)
    before = repository.get_run("retry")
    repository.upsert_run({**before, FIELD: {"invented": True}})
    assert repository.get_run("retry") == before


def test_owned_stage_invocation_returns_without_execution_children_but_cannot_grant_root_stop(tmp_path, completed_chain):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    from dsnnml.service.s3_rbf_recovery import FIELD

    _, _, records = completed_chain
    claim = records[1]["run"][FIELD]
    repository, order = repository_invocation(tmp_path, claim)
    token = authority.begin(repository, "retry", order, "thread")
    started = repository.get_run("retry")
    assert started[authority.FIELD]["scope"] == "s3_rbf_completed_stage_only"
    for fault in (None, {"forged": True}):
        stale = deepcopy(started)
        stale.pop(FIELD)
        if fault is not None:
            stale[FIELD] = fault
        repository.upsert_run(stale)
        assert repository.get_run("retry") == started
    with pytest.raises(ValueError):
        authority.prepare(token, "node", "{}")
    authority.returned(token)
    closed = repository.get_run("retry")
    assert closed[authority.FIELD]["returned"] is True
    assert closed[authority.FIELD]["processes"] == {}
    repository.upsert_run({**closed, "status": "failed"})
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.prepare_recovery(repository, "retry", order)


@pytest.mark.parametrize("fault", ["admitted_hash", "admitted_model", "root_manifest", "imported_claim"])
def test_valid_files_cannot_replace_each_generations_admitted_provenance(completed_chain, fault):
    from dsnnml.service.s3_rbf_recovery import FIELD, prepare_lineage

    order, jobs, saved = completed_chain
    records = deepcopy(saved)
    path = next((jobs / ("source" if fault == "root_manifest" else "third") / "stages").glob("*.json"))
    original = path.read_bytes()
    try:
        if fault.startswith("admitted"):
            if fault == "admitted_hash":
                records[0]["run"][FIELD]["manifest_sha256"] = "a" * 64
            else:
                records[0]["run"][FIELD]["model"]["artifact_id"] = "foreign:lifter:dense_field"
        else:
            manifest = json.loads(original)
            if fault == "root_manifest":
                manifest["unreviewed"] = True  # Valid model, changed ancestor identity.
            else:
                manifest["cache_origin"]["rbf_completed_stage"]["manifest_sha256"] = "a" * 64
            path.write_text(json.dumps(manifest), encoding="utf-8")
        before = snapshot(jobs)
        with pytest.raises(ValueError):
            prepare_lineage(order, jobs, records)
        assert snapshot(jobs) == before
    finally:
        path.write_bytes(original)  # Restore only this new synthetic fixture.


def test_ancestor_read_cannot_hide_late_mutation_of_already_checked_child(completed_chain, monkeypatch):
    from dsnnml.service.s3_rbf_recovery import prepare_lineage

    order, jobs, records = completed_chain
    ancestor = next((jobs / "source/stages").glob("*.json"))
    child = next((jobs / "third/stages").glob("*.json"))
    original_bytes, opened = child.read_bytes(), Path.open
    changed = []

    def intercept(path, *args, **kwargs):
        if path == ancestor and not changed:
            changed.append(True)
            child.write_bytes(original_bytes + b" ")
        return opened(path, *args, **kwargs)

    try:
        monkeypatch.setattr(Path, "open", intercept)
        with pytest.raises(ValueError, match="changed"):
            prepare_lineage(order, jobs, records)
        assert changed
    finally:
        child.write_bytes(original_bytes)


def test_same_admission_observation_reuse_still_rejects_changed_source(completed_chain):
    from dsnnml.service.s3_rbf_recovery import prepare_lineage

    order, jobs, records = completed_chain
    verified = {}
    first = prepare_lineage(order, jobs, records, _verified_states=verified)
    assert prepare_lineage(order, jobs, records, _verified_states=verified) == first
    stage = json.loads(next((jobs / "source/stages").glob("*.json")).read_text("utf-8"))
    source = Path(stage["artifacts"]["model"])
    original = source.read_bytes()
    try:
        source.write_bytes(original + b"synthetic changed model")
        with pytest.raises(ValueError):
            prepare_lineage(order, jobs, records, _verified_states=verified)
    finally:
        source.write_bytes(original)
