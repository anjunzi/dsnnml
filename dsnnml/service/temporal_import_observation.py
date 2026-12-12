"""Prospective owner-side import facts; observation is not retry permission."""

import hashlib
import os
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _bytes, _canonical

FIELD = "temporal_import"
CONTRACT = "temporal-ready-import-invocation-v1"
SNAPSHOT_CONTRACT = "temporal-ready-import-invocation-v2"
OBSERVATION_CONTRACT = "temporal-ready-import-failure-observation-v1"
COPY_OBSERVATION_CONTRACT = "temporal-ready-copy-failure-observation-v1"
COMMITTED_OBSERVATION_CONTRACT = "temporal-ready-committed-import-failure-observation-v1"
OBSERVATION_CONTRACTS = {OBSERVATION_CONTRACT, COPY_OBSERVATION_CONTRACT, COMMITTED_OBSERVATION_CONTRACT}


def _layout(contract):
    if contract == OBSERVATION_CONTRACT:
        return "pod_import_failed_before_first_training", {"partial_basis", "temporary_manifest"}
    if contract == COPY_OBSERVATION_CONTRACT:
        return "pod_copy_failed_before_first_training", {"failure_snapshot"}
    if contract == COMMITTED_OBSERVATION_CONTRACT:
        return "pod_committed_import_failed_before_first_training", {"failure_snapshot"}
    raise ValueError("temporal import observation contract invalid")


def _copy_snapshot(snapshot):
    from dsnnml.service.temporal_import_failure_files import validate

    validate(snapshot)
    copied = snapshot["copy"]
    # An owner-recorded failure may precede the first copied byte. This is
    # distinct from a missing snapshot, or removal of a previously recorded
    # copy: the complete owner snapshot must still match at every recheck.
    if (snapshot["stage"] is not None or (copied is not None
            and re.fullmatch(r"\.checkpoint\.pt\.[0-9a-f]{32}\.tmp", copied["name"]) is None)):
        raise ValueError("temporal copy failure requires its owned uncommitted copy window")


def _committed_snapshot(snapshot):
    from dsnnml.service.temporal_import_failure_files import validate

    validate(snapshot)
    copied, stage = snapshot["copy"], snapshot["stage"]
    if (copied is None or copied["name"] != "checkpoint.pt" or stage is None
            or re.fullmatch(r"[0-9a-f]{20}\.json", stage["name"]) is None):
        raise ValueError("temporal committed import requires its complete copy and committed stage")


def _committed_files(order, jobs_dir, run_id, phase):
    from dsnnml.service.s3_temporal_pod_recovery import read_stage_files
    from dsnnml.service.s3_temporal_recovery import context_for
    from dsnnml.service.temporal_import_failure_files import capture

    snapshot = capture(order, jobs_dir, run_id)
    _committed_snapshot(snapshot)
    context = context_for(order, jobs_dir, run_id)
    claim, _, result = read_stage_files(context, Path(jobs_dir) / run_id / "stages", run_id)
    manifest = result.restored_manifest
    basis = completed_basis(phase)
    if (claim["manifest_sha256"] != snapshot["stage"]["sha256"]
            or _canonical(claim["projection"]) != _canonical(basis["projection"])
            or _canonical(manifest.get("cache_origin", {}).get("temporal_pod_stage")) != _canonical(basis)
            or "sha256:" + snapshot["copy"]["sha256"] != basis["projection"]["checksum"]
            or manifest.get("schema_version") != "1.3"
            or manifest.get("execution_request_id") != f"{run_id}:{context.stage_id}:{context.node_id}"
            or manifest.get("execution_runtime") != {"run_id": run_id, "device": "cpu", "executor": "node_process"}
            or capture(order, jobs_dir, run_id) != snapshot):
        raise ValueError("temporal committed import differs from its owned snapshot or admitted root")
    return {"failure_snapshot": snapshot}


def _observed_files(order, jobs_dir, run_id, phase, contract, *, allow_empty_stage=False):
    if contract == COMMITTED_OBSERVATION_CONTRACT:
        return _committed_files(order, jobs_dir, run_id, phase)
    if contract == COPY_OBSERVATION_CONTRACT:
        from dsnnml.service.temporal_import_failure_files import capture

        snapshot = capture(order, jobs_dir, run_id)
        _copy_snapshot(snapshot)
        return {"failure_snapshot": snapshot}
    if contract != OBSERVATION_CONTRACT:
        raise ValueError("temporal import file observation contract invalid")
    return _files(order, jobs_dir, run_id, phase, allow_empty_stage=allow_empty_stage)


def completed_basis(phase):
    """Select the pinned physical basis, not the logical failed Run source."""
    from dsnnml.service.temporal_pretraining_observation import CONTRACT as FAILED_CONTRACT
    from dsnnml.service.temporal_ready_observation import CONTRACT as READY_CONTRACT

    if type(phase) is not dict:
        raise ValueError("temporal phase must be an admitted observation")
    if phase.get("contract") == FAILED_CONTRACT:
        return None
    for _ in range(64):
        if type(phase) is not dict:
            break
        if phase.get("contract") == READY_CONTRACT:
            return phase["pod_stage"]
        if phase.get("contract") not in OBSERVATION_CONTRACTS:
            break
        phase = phase.get("admitted_source")
    raise ValueError("temporal phase has no bounded qualified completed-basis import executor")


def declaration(run, *, contract=None):
    from dsnnml.service.temporal_pretraining_observation import FIELD as PHASE_FIELD
    from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

    if "s3_temporal_checkpoint_claim" in run:
        from dsnnml.service.temporal_trained_import import declaration as declare_trained

        if contract not in (None, TRAINED_CONTRACT):
            raise ValueError("trained import cannot borrow an unstarted invocation")
        return declare_trained(run)
    contract = SNAPSHOT_CONTRACT if contract is None else contract

    phase = run.get(PHASE_FIELD)
    if phase is None or completed_basis(phase) is None:
        return None
    if (run.get("device") != "cpu" or run.get("execution_mode") != "thread"
            or not run.get("source_job_id") or phase.get("source_job_id") != run["source_job_id"]):
        raise ValueError("temporal import requires its admitted CPU/thread source")
    if contract not in {CONTRACT, SNAPSHOT_CONTRACT}:
        raise ValueError("temporal import invocation version invalid")
    result = {"contract": contract, "claim_sha256": hashlib.sha256(_canonical(phase).encode()).hexdigest(),
              "state": "declared"}
    if contract == SNAPSHOT_CONTRACT:
        result["failure_snapshot"] = None
    return result


def validate_journal(run, journal):
    from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

    fact = journal.get(FIELD)
    if type(fact) is not dict:
        raise ValueError("temporal import invocation missing")
    expected = declaration(run, contract=fact.get("contract"))
    normalized = dict(fact, state="declared")
    if fact.get("contract") in {SNAPSHOT_CONTRACT, TRAINED_CONTRACT}:
        from dsnnml.service.temporal_import_failure_files import validate

        snapshot = fact.get("failure_snapshot")
        if snapshot is not None:
            if fact.get("state") != "failed":
                raise ValueError("temporal import failure snapshot conflicts with invocation state")
            validate(snapshot)
        normalized["failure_snapshot"] = None
    if (expected is None or type(fact) is not dict or set(fact) != set(expected)
            or fact.get("state") not in {"declared", "importing", "failed", "completed"}
            or normalized != expected):
        raise ValueError("temporal import invocation missing or changed")
    return fact["state"]


def _require_recorded_files(journal, observed, contract):
    """v1 stays limited; new invocations must match their owner-time snapshot."""
    if "failure_snapshot" in observed:
        check = _committed_snapshot if contract == COMMITTED_OBSERVATION_CONTRACT else _copy_snapshot
        check(observed["failure_snapshot"])
        if (journal[FIELD]["contract"] != SNAPSHOT_CONTRACT
                or journal[FIELD]["failure_snapshot"] != observed["failure_snapshot"]):
            raise ValueError("temporal import lacks matching prospective owner evidence")
        return
    if journal[FIELD]["contract"] == SNAPSHOT_CONTRACT:
        from dsnnml.service.temporal_import_failure_files import completed_copy_fields

        if completed_copy_fields(journal[FIELD]["failure_snapshot"]) != observed:
            raise ValueError("temporal import files differ from the recorded failure snapshot")


def registration_observation(records, observation):
    """Bind all failed imports and their completed root; perform no file I/O."""
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.temporal_pretraining_observation import FIELD as PHASE_FIELD
    from dsnnml.service.temporal_pretraining_observation import _phase_records
    from dsnnml.service.temporal_ready_observation import registration_observation as register_ready
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    _phase_records(records)
    if len(records) < 2:
        raise ValueError("temporal import registration requires its complete failed-import/root chain")
    keys = {"contract", "recovery_authorized", "phase", "source_job_id", "authority_binding", "admitted_source"}
    basis = completed_basis(observation)
    cursor = observation
    for record in records[:-1]:
        run = record["run"]
        journal = run[AUTHORITY_FIELD]
        if type(cursor) is not dict:
            raise ValueError("temporal import registration observation missing")
        phase, file_keys = _layout(cursor.get("contract"))
        if (set(cursor) != keys | file_keys
                or cursor["phase"] != phase
                or cursor["recovery_authorized"] is not False
                or cursor["source_job_id"] != run["job_id"]
                or cursor["authority_binding"] != journal["binding"]
                or validate_journal(run, journal) != "failed"
                or journal["returned"] is not True or journal["processes"] != {}):
            raise ValueError("temporal import registration differs from its returned no-child invocation")
        if _canonical(cursor["admitted_source"]) != _canonical(run.get(PHASE_FIELD)):
            raise ValueError("temporal import registration lost its admitted completed source")
        _require_recorded_files(journal, {key: cursor[key] for key in file_keys}, cursor["contract"])
        if (cursor["contract"] == COMMITTED_OBSERVATION_CONTRACT
                and "sha256:" + cursor["failure_snapshot"]["copy"]["sha256"] != basis["projection"]["checksum"]):
            raise ValueError("temporal committed import registration differs from original basis")
        if cursor["contract"] == OBSERVATION_CONTRACT:
            partial = cursor["partial_basis"]
            if (type(partial) is not dict or set(partial) != {"sha256", "size_bytes"}
                    or type(partial["size_bytes"]) is not int or not 0 < partial["size_bytes"] <= MAX_ARTIFACT_BYTES
                    or type(partial["sha256"]) is not str
                    or "sha256:" + partial["sha256"] != basis["projection"]["checksum"]):
                raise ValueError("temporal import registration partial basis differs from original source")
            temporary = cursor["temporary_manifest"]
            if temporary is not None and (type(temporary) is not dict
                    or set(temporary) != {"name", "sha256", "size_bytes"}
                    or type(temporary["name"]) is not str
                    or re.fullmatch(r"\.[0-9a-f]{20}\.json\.[0-9a-f]{32}\.tmp", temporary["name"]) is None
                    or type(temporary["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", temporary["sha256"]) is None
                    or type(temporary["size_bytes"]) is not int or not 0 <= temporary["size_bytes"] <= 1024 * 1024
                    or temporary["size_bytes"] == 0 and journal[FIELD]["contract"] != SNAPSHOT_CONTRACT):
                raise ValueError("temporal import registration temporary-file observation invalid")
        cursor = cursor["admitted_source"]
    register_ready(records[-1:], cursor)
    return deepcopy(observation)


def _files(order, jobs_dir, run_id, phase, *, allow_empty_stage=False):
    """Retain partial bytes, never interpret a temporary manifest as committed."""
    from dsnnml.service.s3_temporal_recovery import context_for
    from dsnnml.service.temporal_pretraining_observation import _empty_owned
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    root = Path(jobs_dir) / run_id
    if root.resolve(strict=True) != root.absolute():
        raise ValueError("temporal import workspace redirected")
    context = context_for(order, jobs_dir, run_id)
    stem = hashlib.sha256(f"{context.stage_id}\0{context.node_id}".encode()).hexdigest()[:20]

    def names(path):
        if path.resolve(strict=True) != path.absolute() or path.is_symlink():
            raise ValueError("temporal import partial path redirected")
        with os.scandir(path) as entries:
            # Two entries suffice to reject this single-artifact import window.
            first, second = next(entries, None), next(entries, None)
            if second is not None:
                raise ValueError("temporal import has unexplained partial files")
            return [] if first is None else [first.name]

    if names(root / "restored") != [stem] or names(root / "restored" / stem) != ["checkpoint.pt"]:
        raise ValueError("temporal import does not retain its single completed partial basis")
    partial = _bytes(root / "restored" / stem / "checkpoint.pt", MAX_ARTIFACT_BYTES)
    digest = hashlib.sha256(partial).hexdigest()
    basis = completed_basis(phase)
    if basis is None or "sha256:" + digest != basis["projection"]["checksum"]:
        raise ValueError("temporal import partial basis differs from admitted source")
    pending = names(root / "stages")
    temporary = None
    if pending:
        name = pending[0]
        if re.fullmatch(r"\." + stem + r"\.json\.[0-9a-f]{32}\.tmp", name) is None:
            raise ValueError("temporal import has committed or unexplained stage progress")
        path = root / "stages" / name
        if allow_empty_stage and path.stat().st_size == 0:
            if path.is_symlink() or path.resolve(strict=True) != path.absolute() or not path.is_file():
                raise ValueError("temporal import empty stage redirected or not regular")
            with path.open("rb") as stream:
                body = stream.read(1)
            if body:
                raise ValueError("temporal import empty stage changed while reading")
        else:
            body = _bytes(path, 1024 * 1024)
        temporary = {"name": name, "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)}
    _empty_owned(root / "checkpoints/in_progress")
    _empty_owned(root / "onnx")
    if (root / "card.json").exists() or (root / "card.json").is_symlink():
        raise ValueError("temporal import has unexplained delivery progress")
    for node in order["recipe_snapshot"]["nodes"]:
        _empty_owned(root / "temporal" / hashlib.sha256(node["node_id"].encode()).hexdigest()[:24])
    return {"partial_basis": {"sha256": digest, "size_bytes": len(partial)}, "temporary_manifest": temporary}


def observe(order, jobs_dir, records, *, verified_states=None, inspector=None):
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.temporal_pretraining_observation import FIELD as PHASE_FIELD
    from dsnnml.service.temporal_pretraining_observation import _phase_records
    from dsnnml.service.temporal_ready_observation import observe_root
    from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

    run = records[0]["run"]
    journal = run[AUTHORITY_FIELD]
    if (FIELD not in journal or journal[FIELD].get("state") != "failed"
            or journal[FIELD].get("contract") == TRAINED_CONTRACT):
        return None
    _phase_records(records)
    if len(records) < 2:
        raise ValueError("temporal failed import requires its complete root")
    before, contracts, empty_stages = {}, {}, {}
    for record in records[:-1]:
        run = record["run"]
        journal = run[AUTHORITY_FIELD]
        if (validate_journal(run, journal) != "failed"
                or journal["returned"] is not True or journal["processes"] != {}):
            raise ValueError("temporal failed import requires every returned no-child invocation")
        fact = journal[FIELD]
        snapshot = fact.get("failure_snapshot")
        contract = OBSERVATION_CONTRACT
        if (fact["contract"] == SNAPSHOT_CONTRACT and type(snapshot) is dict
                and type(snapshot.get("stage")) is dict
                and re.fullmatch(r"[0-9a-f]{20}\.json", snapshot["stage"]["name"]) is not None):
            contract = COMMITTED_OBSERVATION_CONTRACT
        if (fact["contract"] == SNAPSHOT_CONTRACT and type(snapshot) is dict
                and (snapshot.get("copy") is None or (type(snapshot.get("copy")) is dict
                    and snapshot["copy"].get("name") != "checkpoint.pt"))):
            contract = COPY_OBSERVATION_CONTRACT
        contracts[run["job_id"]] = contract
        # Only the owner's prospective v2 snapshot can admit this window.
        # Legacy v1 reads retain their original nonempty-stage requirement.
        empty_stages[run["job_id"]] = (fact["contract"] == SNAPSHOT_CONTRACT and type(snapshot) is dict
            and type(snapshot.get("stage")) is dict and snapshot["stage"]["size_bytes"] == 0)
        before[run["job_id"]] = _observed_files(order, jobs_dir, run["job_id"], run[PHASE_FIELD], contract,
            allow_empty_stage=empty_stages[run["job_id"]])
        _require_recorded_files(journal, before[run["job_id"]], contract)
    parent = observe_root(order, jobs_dir, records[-1:], verified_states=verified_states, _inspector=inspector)
    for record in reversed(records[:-1]):
        run = record["run"]
        contract = contracts[run["job_id"]]
        if (parent is None or _canonical(parent) != _canonical(run[PHASE_FIELD])
                or _observed_files(order, jobs_dir, run["job_id"], parent, contract,
                    allow_empty_stage=empty_stages[run["job_id"]]) != before[run["job_id"]]):
            raise ValueError("temporal import source or retained partial files changed")
        parent = {"contract": contract, "recovery_authorized": False,
            "phase": _layout(contract)[0], "source_job_id": run["job_id"],
            "authority_binding": run[AUTHORITY_FIELD]["binding"], "admitted_source": parent, **before[run["job_id"]]}
    return parent


def observe_ancestor(order, jobs_dir, records, *, verified_states=None, inspector=None):
    """Find the complete unstarted import suffix, not a substitute checkpoint."""
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY_FIELD
    from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

    for index in range(1, len(records)):
        journal = records[index]["run"][AUTHORITY_FIELD]
        if (journal.get(FIELD, {}).get("state") == "failed"
                and journal[FIELD].get("contract") != TRAINED_CONTRACT):
            return observe(order, jobs_dir, records[index:], verified_states=verified_states, inspector=inspector)
    return None


def verify_import_files(order, jobs_dir, records, observation):
    """Recheck one failed import's bytes in a worker; no launch credentials."""
    from dsnnml.service.temporal_pretraining_observation import FIELD as PHASE_FIELD
    from dsnnml.service.temporal_pretraining_observation import _phase_records

    _phase_records(records)
    if type(observation) is not dict:
        raise ValueError("temporal failed-import observation missing")
    phase, file_keys = _layout(observation.get("contract"))
    keys = {"contract", "recovery_authorized", "phase", "source_job_id", "authority_binding", "admitted_source"}
    run = records[0]["run"]
    temporary = observation.get("temporary_manifest")
    # Numerical workers receive the already-admitted observation, not launch
    # secrets. Admission/registration separately require matching v2 evidence.
    empty_stage = (type(temporary) is dict and type(temporary.get("size_bytes")) is int
                   and temporary["size_bytes"] == 0)
    if (len(records) < 2 or set(observation) != keys | file_keys
            or observation["phase"] != phase
            or observation["recovery_authorized"] is not False
            or observation["source_job_id"] != run["job_id"]
            or type(observation["authority_binding"]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", observation["authority_binding"]) is None
            or _canonical(observation["admitted_source"]) != _canonical(run.get(PHASE_FIELD))
            or _observed_files(order, jobs_dir, run["job_id"], observation, observation["contract"],
                allow_empty_stage=empty_stage) != {
                key: observation[key] for key in file_keys}):
        raise ValueError("temporal failed-import ancestor differs from retained bytes and phase")
    return observation
