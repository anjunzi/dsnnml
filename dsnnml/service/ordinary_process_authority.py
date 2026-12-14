"""Local CPU/CUDA ordinary execution journal and recorded-process recovery claim.

Reuses OS identity and repository transactions, not another family's authority.
No client evidence, PID discovery, old-Run backfill or arbitrary-tree claim.
"""

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path

from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint, _json_dump
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process

FIELD = "ordinary_launch_authority"
REQUIRED = "ordinary_launch_required"
CLAIM = "ordinary_retry_claim"
CONTRACT = "ordinary-local-cpu-launch-v1"
CUDA_CONTRACT = "ordinary-local-cuda-launch-v1"
SCOPE = "recorded_processes_only"
POD_STAGE_SCOPE = "s3_pod_completed_stage_only"
DMD_STAGE_SCOPE = "s3_dmd_completed_stage_only"
ROM_STAGE_SCOPE = "s3_rom_completed_stage_only"
RBF_STAGE_SCOPE = "s3_rbf_completed_stage_only"
STAGE_SCOPES = {POD_STAGE_SCOPE, DMD_STAGE_SCOPE, ROM_STAGE_SCOPE, RBF_STAGE_SCOPE}


def _stage_family(order):
    from dsnnml.service.s3_rbf_recovery import applies as s3_rbf
    from dsnnml.service.s3_reduction_recovery import applies as s3_pod
    from dsnnml.service.s3_reduction_recovery import applies_dmd, applies_rom

    if s3_pod(order):
        return "pod"
    if applies_dmd(order):
        return "dmd"
    if applies_rom(order):
        return "rom"
    if s3_rbf(order):
        return "rbf"
    raise ValueError("stage-only authority requires an owned standalone reducer")


def _device_contract(device):
    # Public submission resolves auto/cuda to a canonical indexed device before
    # persisting the Run. Never upgrade old CPU evidence into CUDA authority.
    if device == "cpu":
        return CONTRACT
    if isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
        return CUDA_CONTRACT
    raise ValueError("ordinary authority requires a canonical CPU or CUDA device")


def supported_runner(runner):
    from dsnnml.service.runner import DefaultJobRunner
    return type(runner) is DefaultJobRunner and runner._enable_node_processes


def applies(order):
    from dsnnml.service.restart_stop_fence import uses_dedicated_authority
    return bool(order.get("recipe_snapshot", {}).get("nodes")) and not uses_dedicated_authority(order)


def _binding(run, order, *, stage_only=False):
    fields = {key: run.get(key) for key in (
        "job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
        "execution_mode", "delivery_options")}
    if "maintainer_launch" in run:
        fields["maintainer_launch"] = run["maintainer_launch"]
    if "s3_temporal_pod_claim" in run:
        fields["s3_temporal_pod_claim"] = run["s3_temporal_pod_claim"]
    if "s3_temporal_checkpoint_claim" in run:
        fields["s3_temporal_checkpoint_claim"] = run["s3_temporal_checkpoint_claim"]
    if "s3_temporal_pretraining_claim" in run:
        fields["s3_temporal_pretraining_claim"] = run["s3_temporal_pretraining_claim"]
    journal = run.get(FIELD)
    import_fact = journal.get("temporal_import") if type(journal) is dict else None
    if type(import_fact) is dict:
        from dsnnml.service.temporal_import_observation import CONTRACT as LEGACY_IMPORT_CONTRACT

        # Keep old identities unchanged, but a new invocation cannot downgrade
        # its contract to evade owner-time file evidence. Mutable state is not
        # part of the launch identity.
        if import_fact.get("contract") != LEGACY_IMPORT_CONTRACT:
            fields["temporal_import_contract"] = import_fact.get("contract")
    if stage_only:
        field = f"s3_{_stage_family(order)}_stage_claim"
        fields[field] = run.get(field)
    return _fingerprint({"order": order, "run": fields})


def _stage_claim(run, order):
    family = _stage_family(order)
    claim = run.get(f"s3_{family}_stage_claim")
    if family == "rbf":
        from dsnnml.service.s3_rbf_recovery import validate_claim

        if run.get("device") != "cpu" or run.get("execution_mode") != "thread":
            raise ValueError("RBF stage-only invocation requires CPU/thread")
        validate_claim(claim, run.get("source_job_id"))
        return _fingerprint(claim)
    if (run.get("device") != "cpu" or run.get("execution_mode") != "thread"
            or not run.get("source_job_id") or type(claim) is not dict
            or set(claim) != {"contract", "source_job_id", "manifest_sha256"}
            or claim["contract"] != f"s3-{family}-completed-stage-v1"
            or claim["source_job_id"] != run["source_job_id"]
            or type(claim["manifest_sha256"]) is not str
            or not re.fullmatch("[0-9a-f]{64}", claim["manifest_sha256"])):
        raise ValueError("reducer stage-only invocation lacks its admitted source claim")
    return _fingerprint(claim)


def _status(identity):
    if type(identity) is not dict or set(identity) != {"identity", "sha256"}:
        raise ValueError("process capture missing")
    value = observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])
    if value["status"] == "unknown":
        raise ValueError("process observation unknown")
    return value["status"]


def begin(repository, run_id, order, mode):
    if not applies(order):
        return None
    if mode not in {"thread", "process"}:
        raise ValueError("ordinary launch mode invalid")
    before = repository.get_run_with_order(run_id)
    temporal_source_fields = {"s3_temporal_pretraining_claim", "s3_temporal_checkpoint_claim"}
    if before is not None and temporal_source_fields.intersection(before["run"]):
        require_dispatch(repository, run_id)
    owner = capture_pod_process(os.getpid())
    session = getattr(repository, "maintainer_session", None)
    launch = session.require_active(order) if session else None
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if (record is None or record["order"] != order or record["run"].get("status") != "running"
                or FIELD in record["run"] or REQUIRED in record["run"]
                or record["run"].get("execution_mode") != mode):
            raise ValueError("ordinary invocation changed or already started")
        if temporal_source_fields.intersection(record["run"]) and (record != before or mode != "thread"):
            raise ValueError("temporal pretraining invocation changed or requires qualified thread mode")
        if launch is not None:
            record["run"]["maintainer_launch"] = launch
        from dsnnml.service.s3_rbf_recovery import applies as s3_rbf
        from dsnnml.service.s3_reduction_recovery import applies as s3_pod
        from dsnnml.service.s3_reduction_recovery import applies_dmd, applies_rom

        stage_only = bool((s3_pod(order) or applies_dmd(order) or applies_rom(order) or s3_rbf(order)) and record["run"].get("source_job_id"))
        value = dict(contract=_device_contract(record["run"].get("device")), scope=f"s3_{_stage_family(order)}_completed_stage_only" if stage_only else SCOPE,
                     nonce=uuid.uuid4().hex, binding=_binding(record["run"], order, stage_only=stage_only),
                     mode=mode, owner=owner, processes={}, returned=False)
        if stage_only:
            value["stage_only"] = {"contract": f"s3-{_stage_family(order)}-no-child-invocation-v1",
                                   "claim_sha256": _stage_claim(record["run"], order),
                                   "state": "declared_no_child"}
        from dsnnml.service.temporal_import_observation import FIELD as IMPORT_FIELD
        from dsnnml.service.temporal_import_observation import declaration

        import_fact = declaration(record["run"])
        if import_fact is not None:
            value[IMPORT_FIELD] = import_fact
            value["binding"] = _binding({**record["run"], FIELD: value}, order, stage_only=stage_only)
        repository._upsert_run(connection, {**record["run"], FIELD: value, REQUIRED: True})
    return dict(db_path=str(repository.db_path.absolute()), run_id=run_id, nonce=value["nonce"], binding=value["binding"])


@contextmanager
def _change(token, role):
    actor = capture_pod_process(os.getpid())
    path = Path(token["db_path"])
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("ordinary authority path changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            record = ProductionOrderRepository._run_with_order(connection, token["run_id"])
            value = record["run"].get(FIELD) if record else None
            if (not isinstance(value, dict) or record["run"].get(REQUIRED) is not True
                    or value.get("contract") != _device_contract(record["run"].get("device")) or value.get("nonce") != token["nonce"]
                    or value.get("scope") not in {SCOPE, *STAGE_SCOPES}
                    or value.get("binding") != token["binding"] or value["binding"] != _binding(
                        record["run"], record["order"], stage_only=value.get("scope") in STAGE_SCOPES)
                    or record["run"].get("status") not in {"running", "canceling"} or value.get("returned") is not False):
                raise ValueError("ordinary launch authority changed or closed")
            if value["scope"] in STAGE_SCOPES:
                family = _stage_family(record["order"])
                expected = {"contract": f"s3-{family}-no-child-invocation-v1",
                            "claim_sha256": _stage_claim(record["run"], record["order"]),
                            "state": "declared_no_child"}
                if (role != "owner" or value.get("stage_only") != expected or value["processes"] != {}
                        or value["scope"] != f"s3_{family}_completed_stage_only"):
                    raise ValueError("POD stage-only invocation cannot launch or record children")
            expected = value["owner"]
            if role == "node" and value["mode"] == "process":
                entry = value["processes"].get("run", {})
                if entry.get("state") != "bound":
                    raise ValueError("ordinary isolated Run not bound")
                expected = entry["process"]
            if role == "sac_guardian":
                from dsnnml.service.linux_sac_supervision import required

                if not required(record["run"]) or value["mode"] != "thread" or len(value["processes"]) != 1:
                    raise ValueError("expected a single SAC supervisor")
                entry = next(iter(value["processes"].values()))
                if entry.get("role") != "node" or entry.get("state") != "bound":
                    raise ValueError("SAC supervisor is not bound")
                expected = entry["process"]
            if actor != expected:
                raise ValueError("ordinary launch caller is not its owner")
            if "temporal_import" in value:
                from dsnnml.service.temporal_import_observation import validate_journal

                validate_journal(record["run"], value)
            yield value, record["order"]
            record["run"][FIELD] = value
            connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (_json_dump(record["run"]), token["run_id"]))


def prepare(token, role, request_json=None):
    if role not in {"run", "node"}:
        raise ValueError("invalid ordinary process role")
    with _change(token, role) as (value, order):
        if "temporal_import" in value and value["temporal_import"]["state"] != "completed":
            raise ValueError("temporal import must complete before any child launch")
        key, entry = "run", {"state": "intent", "role": role}
        if role == "node":
            request = json.loads(request_json)
            envelope = request["envelope"]
            key = request["request_id"]
            node_id = envelope["node_id"]
            if (request["runtime"]["run_id"] != token["run_id"]
                    or key != f"{token['run_id']}:{envelope['stage_id']}:{node_id}"
                    or not any(n["node_id"] == node_id and n["component"] == envelope["component"]
                               for n in order["recipe_snapshot"]["nodes"])):
                raise ValueError("ordinary node request differs from its Run")
            entry.update(request_sha256=hashlib.sha256(request_json.encode('utf-8')).hexdigest(), node_id=node_id)
        elif value["mode"] != "process":
            raise ValueError("thread invocation cannot launch an isolated Run")
        if key in value["processes"] or len(value["processes"]) >= 65:
            raise ValueError("ordinary launch repeated or excessive")
        value["processes"][key] = entry
        return key


def bind(token, role, key, pid):
    with _change(token, role) as (value, _):
        entry = value["processes"].get(key, {})
        if entry.get("state") != "intent" or entry.get("role") != role:
            raise ValueError("ordinary launch intent unavailable")
        identity = capture_pod_process(pid)
        if (identity["identity"]["scope"] != value["owner"]["identity"]["scope"]
                or pid in {os.getpid(), value["owner"]["identity"]["pid"]}):
            raise ValueError("ordinary child identity differs from owned scope")
        entry.update(state="bound", process=identity)


def stopped(token, role, key, process):
    """Called by the owning supervisor only after join/cleanup, never by child."""
    with _change(token, role) as (value, _):
        entry = value["processes"].get(key, {})
        if (entry.get("state") != "bound" or entry.get("role") != role
                or process.pid != entry["process"]["identity"]["pid"] or process.is_alive()
                or type(process.exitcode) is not int or _status(entry["process"]) != "stopped"):
            raise ValueError("ordinary process stop not proven")
        entry.update(state="stopped", exitcode=process.exitcode)


def untracked(token):
    # Preserve inline/custom routing but do not issue a positive recovery claim.
    with _change(token, "node") as (value, _):
        value["processes"]["untracked"] = {"state": "unknown", "role": "node"}


def returned(token):
    with _change(token, "owner") as (value, _):
        if value["scope"] in STAGE_SCOPES:
            value["stage_only"]["state"] = "returned_no_child"
        value["returned"] = True  # Invocation return is not child stop evidence.


def observe_invocation(repository, before, token, *, returned=False):
    """Pin Run/order and launch identity while the owned journal advances.

    Only the actual owner may use this live observation. Mutable child entries
    are not discarded as untrusted metadata: final observation validates every
    recorded child with the same OS checks used for failed-source recovery.
    """
    current = repository.get_run_with_order(token["run_id"])
    expected, observed = deepcopy(before), deepcopy(current)
    if not expected or not observed:
        raise ValueError("ordinary invocation authority missing")
    first = expected["run"].pop(FIELD, None)
    latest = observed["run"].pop(FIELD, None)
    if (type(first) is not dict or type(latest) is not dict
            or set(first) != {"contract", "scope", "nonce", "binding", "mode", "owner", "processes", "returned"}
            or set(latest) != set(first) or first["processes"] != {} or first["returned"] is not False
            or latest["returned"] is not returned or first["scope"] != SCOPE
            or expected != observed or observed["run"].get(REQUIRED) is not True
            or observed["run"].get("status") != "running"
            or first["owner"] != capture_pod_process(os.getpid())
            or token != dict(db_path=str(repository.db_path.absolute()), run_id=observed["run"]["job_id"],
                             nonce=first["nonce"], binding=first["binding"])
            or first["binding"] != _binding(current["run"], current["order"])
            or any(first[key] != latest[key] for key in first if key not in {"processes", "returned"})):
        raise ValueError("ordinary invocation identity or immutable authority changed")
    if returned:
        _check(current, allowed_statuses=("running",))
    return current


@contextmanager
def temporal_import(token):
    """Record a real inline import, before I/O, by its enrolled owner only."""
    from dsnnml.service.temporal_import_observation import SNAPSHOT_CONTRACT
    from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

    with _change(token, "owner") as (value, order):
        fact = value.get("temporal_import")
        if (value["mode"] != "thread" or value["scope"] != SCOPE or value["processes"] != {}
                or type(fact) is not dict or fact.get("state") != "declared"):
            raise ValueError("temporal import requires an unused declared owner invocation")
        fact["state"] = "importing"
        snapshot_required = fact["contract"] in {SNAPSHOT_CONTRACT, TRAINED_CONTRACT}
    outcome = "failed"
    try:
        yield
        outcome = "completed"
    finally:
        snapshot = None
        if outcome == "failed" and snapshot_required:
            from dsnnml.service.temporal_import_failure_files import capture

            try:
                # No file reads while holding the SQLite transaction. A failed
                # capture remains explicitly unknown; keep the original I/O
                # exception and still allow the owner to record its return.
                snapshot = capture(order, Path(token["db_path"]).parent, token["run_id"])
            except Exception:
                # Snapshot capture is secondary evidence, not the original
                # failed operation. Any ordinary capture failure stays unknown.
                snapshot = None
        with _change(token, "owner") as (value, _):
            if value["processes"] != {} or value["temporal_import"]["state"] != "importing":
                raise ValueError("temporal import invocation changed before return")
            value["temporal_import"]["state"] = outcome
            if snapshot_required:
                value["temporal_import"]["failure_snapshot"] = snapshot


def _check(record, stop_observer=None, *, allowed_statuses=("failed",)):
    status = stop_observer or _status
    run, order = record["run"], record["order"]
    value = run.get(FIELD)
    stage_only = isinstance(value, dict) and value.get("scope") in STAGE_SCOPES
    fields = {"contract", "scope", "nonce", "binding", "mode", "owner", "processes", "returned"}
    if stage_only:
        fields.add("stage_only")
    import_recorded = isinstance(value, dict) and "temporal_import" in value
    if import_recorded:
        fields.add("temporal_import")
    if (run.get("status") not in allowed_statuses or run.get(REQUIRED) is not True
            or type(value) is not dict or set(value) != fields
            or value["contract"] != _device_contract(run.get("device")) or value["scope"] not in {SCOPE, *STAGE_SCOPES}
            or value["binding"] != _binding(run, order, stage_only=stage_only)
            or type(value["nonce"]) is not str or not re.fullmatch('[0-9a-f]{32}', value["nonce"])
            or value["mode"] not in {"thread", "process"} or value["mode"] != run.get("execution_mode")
            or type(value["returned"]) is not bool):
        raise ValueError("ordinary authority missing or changed")
    if status(value["owner"]) != "stopped" and not value["returned"]:
        raise ValueError("ordinary invocation owner still active")
    processes = value["processes"]
    if import_recorded:
        from dsnnml.service.temporal_import_observation import validate_journal

        state = validate_journal(run, value)
        if stage_only or value["scope"] != SCOPE:
            raise ValueError("temporal import cannot borrow stage-only authority")
        if state == "failed" and value["returned"] is True and processes == {}:
            from dsnnml.service.temporal_import_observation import SNAPSHOT_CONTRACT
            from dsnnml.service.temporal_trained_import import INVOCATION as TRAINED_CONTRACT

            if (value["temporal_import"]["contract"] in {SNAPSHOT_CONTRACT, TRAINED_CONTRACT}
                    and value["temporal_import"]["failure_snapshot"] is None):
                raise ValueError("temporal import failure snapshot was not proven by its owner")
            return  # Source/partial-byte observations are still required below.
        if state != "completed":
            raise ValueError("temporal import return or completion unproven")
    if stage_only:
        family = _stage_family(order)
        expected = {"contract": f"s3-{family}-no-child-invocation-v1", "claim_sha256": _stage_claim(run, order),
                    "state": "returned_no_child"}
        if (value["returned"] is not True or processes != {} or value["stage_only"] != expected
                or value["scope"] != f"s3_{family}_completed_stage_only"):
            raise ValueError("POD stage-only return is unproven")
        return
    if (type(processes) is not dict or not processes or len(processes) > 65
            or not any(key != "run" for key in processes)
            or value["mode"] == "thread" and "run" in processes):
        raise ValueError("ordinary process inventory invalid")
    identities = {value["owner"]["sha256"]}
    from dsnnml.service import linux_sac_supervision

    tree_required = linux_sac_supervision.required(run)
    if tree_required and (len(processes) != 1 or value["mode"] != "thread"):
        raise ValueError("invalid SAC supervisor inventory")
    for key, entry in processes.items():
        if type(entry) is not dict or entry.get("state") not in {"bound", "stopped"}:
            raise ValueError("ordinary launch intent unresolved")
        role = "run" if key == "run" else "node"
        expected = {"state", "role", "process"} | ({"node_id", "request_sha256"} if role == "node" else set())
        if tree_required:
            expected.add("sac_tree")
            linux_sac_supervision.verify(value, key, entry, status)
        if entry["state"] == "stopped":
            expected.add("exitcode")
            if type(entry.get("exitcode")) is not int:
                raise ValueError("ordinary stored exit invalid")
        if set(entry) != expected or entry["role"] != role or status(entry["process"]) != "stopped":
            raise ValueError("ordinary recorded process still live or unknown")
        if entry["process"]["identity"]["scope"] != value["owner"]["identity"]["scope"]:
            raise ValueError("ordinary process scope changed")
        if entry["process"]["sha256"] in identities:
            raise ValueError("ordinary process identity repeated")
        identities.add(entry["process"]["sha256"])
        if role == "node":
            if (type(entry["request_sha256"]) is not str or not re.fullmatch('[0-9a-f]{64}', entry["request_sha256"])
                    or not any(n["node_id"] == entry["node_id"] for n in order["recipe_snapshot"]["nodes"])
                    or not key.startswith(run["job_id"] + ":") or not key.endswith(":" + entry["node_id"])
                    or value["mode"] == "process" and "run" not in processes):
                raise ValueError("ordinary node binding incomplete")


def _claim(records, run_id):
    stage_records = [record for record in records if record["run"].get(FIELD, {}).get("scope") in STAGE_SCOPES]
    family = _stage_family(stage_records[0]["order"]) if stage_records else None
    return dict(contract=f"ordinary-{family}-stage-stop-claim-v1" if family else "ordinary-recorded-stop-claim-v1",
                scope=f"recorded_processes_and_{family}_stage_only" if family else SCOPE, run_id=run_id,
                source_run_id=records[0]["run"]["job_id"], lineage_sha256=_fingerprint({"records": records}))


def prepare_recovery(repository, source_id, order, *, _rbf_verified_states=None, _temporal_verified_states=None,
                     _temporal_inspector=None, _temporal_ready_verified_states=None, _temporal_ready_inspector=None):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    try:
        records, seen = [], set()
        while source_id:
            if source_id in seen or len(records) >= 64:
                raise ValueError("ordinary lineage cyclic or excessive")
            seen.add(source_id)
            record = repository.get_run_with_order(source_id)
            if record is None or record["order"] != order or not applies(order):
                raise ValueError("ordinary source order missing or changed")
            session = getattr(repository, "maintainer_session", None)
            if "maintainer_launch" in record["run"] and session is None:
                raise ValueError("maintainer-enrolled source requires live host authorization")
            observer = session.stop_observer(record) if session else None
            _check(record, observer)
            records.append(record)
            source_id = record["run"].get("source_job_id")
        root = records[-1]["run"]["job_id"]
        for index, record in enumerate(records):
            run = record["run"]
            if (run.get("root_job_id") != root or type(run.get("attempt")) is not int
                    or run["attempt"] != len(records) - index):
                raise ValueError("ordinary ancestor lineage changed")
            if index + 1 < len(records):
                if run.get(CLAIM) != _claim(records[index + 1:], run["job_id"]):
                    raise ValueError("ordinary ancestor claim changed")
            elif CLAIM in run:
                raise ValueError("ordinary root carries a retry claim")
            if run[FIELD]["scope"] in STAGE_SCOPES - {RBF_STAGE_SCOPE}:
                from dsnnml.service.s3_reduction_recovery import prepare as prepare_stage

                if prepare_stage(order, repository.jobs_dir, run["source_job_id"]) != run.get(f"s3_{_stage_family(order)}_stage_claim"):
                    raise ValueError("POD ancestor completed-stage evidence changed")
        from dsnnml.service.s3_rbf_recovery import applies as s3_rbf
        from dsnnml.service.s3_rbf_recovery import prepare_lineage

        verified_states = {} if _rbf_verified_states is None else _rbf_verified_states
        rbf_stages = prepare_lineage(order, repository.jobs_dir, records,
            _verified_states=verified_states)["stages"] if s3_rbf(order) else None
        from dsnnml.service.s3_temporal_recovery import FIELD as TEMPORAL_FIELD
        from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD as TEMPORAL_TRAINING_FIELD
        from dsnnml.service.s3_temporal_recovery import applies as s3_temporal
        from dsnnml.service.s3_temporal_recovery import prepare_lineage as prepare_temporal
        from dsnnml.service.temporal_pretraining_observation import (
            observe_failed_ancestor,
            observe_if_failed,
        )

        temporal_verified = {} if _temporal_verified_states is None else _temporal_verified_states
        from dsnnml.service.temporal_import_observation import observe as observe_import
        from dsnnml.service.temporal_import_observation import (
            observe_ancestor as observe_import_ancestor,
        )

        ready_verified = {} if _temporal_ready_verified_states is None else _temporal_ready_verified_states
        from dsnnml.service.temporal_trained_import import observe as observe_trained_imports

        temporal_imports = observe_trained_imports(order, repository.jobs_dir, records) if s3_temporal(order) else {}
        temporal_import_failure = (observe_import(order, repository.jobs_dir, records,
            verified_states=ready_verified, inspector=_temporal_ready_inspector) if s3_temporal(order) else None)
        temporal_pretraining = (observe_if_failed(order, repository.jobs_dir, records)
            if s3_temporal(order) and temporal_import_failure is None else None)
        from dsnnml.service.temporal_ready_observation import observe_root

        temporal_ready = (observe_root(order, repository.jobs_dir, records, verified_states=ready_verified,
                                      _inspector=_temporal_ready_inspector)
            if s3_temporal(order) and temporal_pretraining is None and temporal_import_failure is None else None)
        temporal_phase_ancestor = (observe_import_ancestor(order, repository.jobs_dir, records,
            verified_states=ready_verified, inspector=_temporal_ready_inspector)
            if s3_temporal(order) and temporal_pretraining is None and temporal_import_failure is None and len(records) > 1 else None)
        if s3_temporal(order) and temporal_pretraining is None and temporal_import_failure is None and temporal_phase_ancestor is None and len(records) > 1:
            temporal_phase_ancestor = observe_failed_ancestor(order, repository.jobs_dir, records)
        if s3_temporal(order) and temporal_pretraining is None and temporal_import_failure is None and temporal_phase_ancestor is None and len(records) > 1:
            temporal_phase_ancestor = observe_root(order, repository.jobs_dir, records[-1:], verified_states=ready_verified,
                                                  _inspector=_temporal_ready_inspector)
        temporal = prepare_temporal(order, repository.jobs_dir, records, include_training=True,
            _verified_states=temporal_verified, pretraining=temporal_phase_ancestor, _inspector=_temporal_inspector,
            imports=temporal_imports
            ) if s3_temporal(order) and temporal_pretraining is None and temporal_ready is None and temporal_import_failure is None else None
        if temporal_imports and temporal is None:
            raise ValueError("trained import gaps cannot be interpreted as unstarted training")
        temporal_pod_stages = temporal["pod_stages"] if temporal is not None else None
        temporal_training = temporal["training"] if temporal is not None else None
        # A detached proposal for the original reservation transaction. This
        # carries no launch permission; registration still compares every
        # field with the complete source observations and durable ancestry.
        temporal_retry_fields = deepcopy({TEMPORAL_FIELD: temporal_pod_stages[0],
            TEMPORAL_TRAINING_FIELD: temporal_training[0]}) if temporal is not None else None
        if any(repository.get_run_with_order(r["run"]["job_id"]) != r for r in records):
            raise ValueError("ordinary authority changed during observation")
    except (ValueError, OSError, KeyError, TypeError, IndexError, sqlite3.DatabaseError) as exc:
        raise RecoveryStopUnverifiedError("普通训练来源或祖先的持久启动/停止凭据未通过校验；拒绝恢复，不补造旧凭据或重新训练。") from exc

    def recheck():
        refreshed = prepare_recovery(repository, records[0]["run"]["job_id"], order,
                                     _rbf_verified_states=verified_states, _temporal_verified_states=temporal_verified,
                                     _temporal_inspector=_temporal_inspector, _temporal_ready_verified_states=ready_verified,
                                     _temporal_ready_inspector=_temporal_ready_inspector)
        if (refreshed["records"] != records
                or refreshed["ordinary_recovery"].get("temporal_trained_imports", {}) != temporal_imports
                or refreshed["ordinary_recovery"].get("temporal_import_failure") != temporal_import_failure
                or refreshed["ordinary_recovery"].get("temporal_pretraining") != temporal_pretraining
                or refreshed["ordinary_recovery"].get("temporal_pod_ready") != temporal_ready
                or refreshed["ordinary_recovery"].get("temporal_pretraining_ancestor") != temporal_phase_ancestor
                or refreshed["ordinary_recovery"].get("rbf_stages") != rbf_stages
                or refreshed["ordinary_recovery"].get("temporal_pod_stages") != temporal_pod_stages
                or refreshed["ordinary_recovery"].get("temporal_training") != temporal_training):
            raise RecoveryStopUnverifiedError("普通训练来源在受理前发生变化；停止凭据需要重新核对。")
    return dict(records=records, recheck=recheck,
        **({"temporal_retry_fields": temporal_retry_fields} if temporal_retry_fields is not None else {}),
        ordinary_recovery={
        "contract": _device_contract(records[0]["run"].get("device")),
        "lineage_sha256": _fingerprint({"records": records}),
        **({"temporal_trained_imports": temporal_imports} if temporal_imports else {}),
        **({"temporal_import_failure": temporal_import_failure} if temporal_import_failure is not None else {}),
        **({"rbf_stages": rbf_stages} if rbf_stages is not None else {}),
        **({"temporal_pod_stages": temporal_pod_stages, "temporal_training": temporal_training}
           if temporal_pod_stages is not None else {}),
        **({"temporal_pretraining": temporal_pretraining} if temporal_pretraining is not None else {}),
        **({"temporal_pod_ready": temporal_ready} if temporal_ready is not None else {}),
        **({"temporal_pretraining_ancestor": temporal_phase_ancestor} if temporal_phase_ancestor is not None else {})})


def registration_claim(records, initial_run, evidence):
    from dsnnml.service.s3_rbf_recovery import FIELD as RBF_FIELD
    from dsnnml.service.s3_rbf_recovery import applies as s3_rbf
    from dsnnml.service.s3_rbf_recovery import validate_claim

    expected = {"contract": _device_contract(records[0]["run"].get("device")), "lineage_sha256": _fingerprint({"records": records})}
    if s3_rbf(records[0]["order"]):
        stages = evidence.get("rbf_stages")
        if type(stages) is not list or len(stages) != len(records) or not stages:
            raise ValueError("RBF registration requires all observed stages")
        for index, (record, stage) in enumerate(zip(records, stages)):
            validate_claim(stage, record["run"]["job_id"])
            parent = stages[index + 1] if index + 1 < len(stages) else None
            if (stage["model"] != stages[-1]["model"]
                    or stage["origin_source_job_id"] != (parent["source_job_id"] if parent else None)
                    or record["run"].get(RBF_FIELD) != parent):
                raise ValueError("RBF registration lineage differs from stage observations")
        validate_claim(initial_run.get(RBF_FIELD), records[0]["run"]["job_id"])
        if initial_run[RBF_FIELD] != stages[0]:
            raise ValueError("RBF pending Run differs from observed direct stage")
        expected["rbf_stages"] = stages
    elif RBF_FIELD in initial_run:
        raise ValueError("RBF stage claim requires an owned RBF S3 order")
    from dsnnml.service.s3_temporal_recovery import FIELD as TEMPORAL_FIELD
    from dsnnml.service.s3_temporal_recovery import (
        TRAINING_FIELD,
        registration_phase,
        registration_stages,
        registration_training,
    )
    from dsnnml.service.s3_temporal_recovery import applies as s3_temporal
    from dsnnml.service.temporal_pretraining_observation import FIELD as PRETRAINING_FIELD
    from dsnnml.service.temporal_pretraining_observation import registration_observation

    if s3_temporal(records[0]["order"]):
        if "temporal_import_failure" in evidence:
            from dsnnml.service.temporal_import_observation import (
                registration_observation as register_import,
            )

            observed = register_import(records, evidence["temporal_import_failure"])
            if (TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run
                    or _json_dump(initial_run.get(PRETRAINING_FIELD)) != _json_dump(observed)):
                raise ValueError("temporal pending Run differs from its failed import observation")
            expected["temporal_import_failure"] = observed
        elif "temporal_pod_ready" in evidence:
            from dsnnml.service.temporal_ready_observation import (
                registration_observation as register_ready,
            )

            observed = register_ready(records, evidence["temporal_pod_ready"])
            if (TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run
                    or _json_dump(initial_run.get(PRETRAINING_FIELD)) != _json_dump(observed)):
                raise ValueError("temporal pending Run differs from completed unstarted POD")
            expected["temporal_pod_ready"] = observed
        elif "temporal_pretraining" in evidence:
            observed = registration_observation(records, evidence)
            if (TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run
                    or _json_dump(initial_run.get(PRETRAINING_FIELD)) != _json_dump(observed)):
                raise ValueError("temporal pending Run differs from observed pretraining phase")
            expected["temporal_pretraining"] = observed
        else:
            if PRETRAINING_FIELD in initial_run:
                raise ValueError("temporal trained lineage cannot carry a pretraining observation")
            from dsnnml.service.temporal_trained_import import EVIDENCE
            from dsnnml.service.temporal_trained_import import (
                registration as register_trained_imports,
            )

            imports = register_trained_imports(records, evidence.get(EVIDENCE, {}))
            if imports:
                expected[EVIDENCE] = imports
            expected["temporal_pod_stages"] = registration_stages(records, initial_run, evidence)
            expected["temporal_training"] = registration_training(records, initial_run, evidence)
            phase = registration_phase(records, evidence)
            if phase is not None:
                expected["temporal_pretraining_ancestor"] = phase
    elif TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run or PRETRAINING_FIELD in initial_run:
        raise ValueError("temporal POD observation requires an owned same-grid S3 order")
    if (evidence != expected
            or initial_run.get("source_job_id") != records[0]["run"]["job_id"]):
        raise ValueError("ordinary registration observation changed")
    return _claim(records, initial_run["job_id"])


def require_dispatch(repository, run_id, *, _temporal_inspector=None, _temporal_ready_inspector=None):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    current = repository.get_run_with_order(run_id)
    if current is None or not current["run"].get("source_job_id"):
        return
    if CLAIM not in current["run"]:
        raise RecoveryStopUnverifiedError("普通训练恢复缺少受理时固定的停止凭据；拒绝执行。")
    guard = prepare_recovery(repository, current["run"]["source_job_id"], current["order"],
                             _temporal_inspector=_temporal_inspector, _temporal_ready_inspector=_temporal_ready_inspector)
    phase = guard["ordinary_recovery"].get("temporal_pretraining", guard["ordinary_recovery"].get(
        "temporal_pod_ready", guard["ordinary_recovery"].get("temporal_import_failure")))
    if phase is not None:
        if _json_dump(current["run"].get("s3_temporal_pretraining_claim")) != _json_dump(phase):
            raise RecoveryStopUnverifiedError("同网格排队来源未启动阶段已变化；拒绝执行。")
        if current["run"].get("device") != "cpu" or current["run"].get("execution_mode") != "thread":
            raise RecoveryStopUnverifiedError("同网格未启动阶段仅接通CPU/thread执行；拒绝其它模式。")
    elif "s3_temporal_pretraining_claim" in current["run"]:
        raise RecoveryStopUnverifiedError("已训练来源与排队未启动阶段声明冲突；拒绝执行。")
    stages = guard["ordinary_recovery"].get("rbf_stages")
    if stages is not None and current["run"].get("s3_rbf_stage_claim") != stages[0]:
        raise RecoveryStopUnverifiedError("RBF排队来源阶段已变化；拒绝导入或重新拟合。")
    temporal_stages = guard["ordinary_recovery"].get("temporal_pod_stages")
    if temporal_stages is not None and current["run"].get("s3_temporal_pod_claim") != temporal_stages[0]:
        raise RecoveryStopUnverifiedError("同网格时序排队来源POD阶段已变化；拒绝导入或重新拟合。")
    temporal_training = guard["ordinary_recovery"].get("temporal_training")
    if temporal_training is not None and current["run"].get("s3_temporal_checkpoint_claim") != temporal_training[0]:
        raise RecoveryStopUnverifiedError("同网格时序排队来源训练检查点已变化；拒绝恢复或重新训练。")
    if current["run"][CLAIM] != _claim(guard["records"], run_id) or repository.get_run_with_order(run_id) != current:
        raise RecoveryStopUnverifiedError("普通训练恢复的排队来源凭据已变化；拒绝执行。")
    return guard
