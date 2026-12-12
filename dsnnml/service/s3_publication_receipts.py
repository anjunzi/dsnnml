"""Append fixed-version object receipts, never upload or authorize recovery.

Use the original Run's registered intent. Local checks and full fixed-version
remote reads run outside SQLite transactions; the commit rechecks authority.
The manifest is derived from fixed model/card receipts, never Run success.
"""

import hashlib
import json
import re
from contextlib import closing
from copy import deepcopy
from urllib.parse import parse_qs, urlsplit

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore, object_uri
from dsnnml.service.s3_publication_intent import load_publication_intent
from dsnnml.service.s3_publication_repository import (
    FIELD,
    _json,
    _state_precedes,
    _without_publication,
)


def _receipt_metadata(intent, config, role, uri, receipts=None):
    if role not in config.roles or not isinstance(uri, str):
        raise OrderConflictError("publication receipt role/reference is invalid")
    record = json.loads(intent.payload)
    if role == "manifest":
        payload = _manifest_payload(intent, config, receipts)
        metadata = dict(size_bytes=len(payload), checksum="sha256:" + hashlib.sha256(payload).hexdigest())
        suffix = "/manifest.json"
    else:
        metadata = record["objects"][role]
        suffix = "/objects/" + ("model.onnx" if role == "model" else role + ".json")
    key = config.profile.write_prefixes[0] + "publications/" + intent.checksum[7:] + suffix
    try:
        query = parse_qs(urlsplit(uri).query, keep_blank_values=True, strict_parsing=True)
        if set(query) != {"versionId"} or len(query["versionId"]) != 1:
            raise ValueError
        canonical = object_uri(config.profile.bucket, key, query["versionId"][0])
        if uri != canonical:
            raise ValueError
    except (ValueError, TypeError, S3ArtifactStoreError):
        raise OrderConflictError("publication requires the exact intent-bound canonical object version") from None
    return dict(uri=uri, size_bytes=metadata["size_bytes"], checksum=metadata["checksum"])


def validate_state(state, intent, config):
    """Check persisted metadata, without granting remote/content authenticity."""
    if (type(state) is not dict
            or set(state) - {"result_checksum"} != {"contract", "intent_json", "intent_checksum", "receipts", "phase"}
            or "result_checksum" in state and (type(state["result_checksum"]) is not str
                                              or re.fullmatch(r"sha256:[0-9a-f]{64}", state["result_checksum"]) is None)
            or state["contract"] != intent.state_contract or state["phase"] != "prepared"
            or state["intent_json"] != intent.payload.decode("utf-8")
            or state["intent_checksum"] != intent.checksum or type(state["receipts"]) is not dict):
        raise OrderConflictError("publication state no longer matches its fixed intent")
    for role, receipt in state["receipts"].items():
        if type(receipt) is not dict or set(receipt) != {"uri", "size_bytes", "checksum"}:
            raise OrderConflictError("publication receipt metadata is invalid")
        actual = _receipt_metadata(intent, config, role, receipt["uri"], state["receipts"])
        if type(receipt["size_bytes"]) is not int or _json(receipt) != _json(actual):
            raise OrderConflictError("publication receipt does not match original bytes")


def _manifest_payload(intent, config, receipts):
    """Deterministic remote-safe projection, not a copy of the private intent."""
    source_roles = tuple(role for role in config.roles if role != "manifest")
    if (type(receipts) is not dict or not set(source_roles).issubset(receipts)
            or set(receipts) - set(config.roles)):
        required = "both fixed" if config.component == "LSTMBlackbox" else "all configured fixed"
        raise OrderConflictError("publication manifest requires " + required + " object receipts")
    objects = {}
    for role in source_roles:
        value = receipts[role]
        if type(value) is not dict or set(value) != {"uri", "size_bytes", "checksum"}:
            raise OrderConflictError("publication manifest object metadata is invalid")
        objects[role] = _receipt_metadata(intent, config, role, value["uri"])
        if type(value["size_bytes"]) is not int or _json(value) != _json(objects[role]):
            raise OrderConflictError("publication manifest object differs from original intent")
    original = json.loads(intent.payload)
    manifest = dict(schema_version="s3-run-manifest-v1", qualification="storage_receipt_only",
                         storage_profile=config.profile.name, source_run_id=original["source_run_id"],
                         order_id=original["order_id"], order_checksum=original["order_checksum"],
                         intent_checksum=intent.checksum, objects=objects)
    if config.component != "LSTMBlackbox":
        manifest.update(schema_version="s3-run-manifest-" + config.contract_version,
                        **config.target_identity)
    payload = _json(manifest).encode("utf-8")
    if (len(payload) > original["manifest_budget_bytes"] or len(payload) > config.profile.max_object_bytes
            or original["total_source_bytes"] + len(payload) > config.profile.max_publication_bytes):
        raise OrderConflictError("publication manifest exceeds its fixed budget")
    return payload


def _checked_intent(repository, expected, config):
    if (type(expected) is not dict or set(expected) != {"run", "order"}
            or type(expected["run"]) is not dict or type(expected["order"]) is not dict):
        raise OrderConflictError("publication receipt requires a registered authoritative Run")
    run, order = expected["run"], expected["order"]
    job_id, order_id = run.get("job_id"), order.get("order_id")
    if (not isinstance(job_id, str) or not repository._valid_id(job_id)
            or run.get("order_id") != order_id or run.get("status") != "running"
            or run.get("cancel_requested") or type(run.get(FIELD)) is not dict):
        raise OrderConflictError("publication receipt requires the unchanged running source")
    state = run[FIELD]
    if not isinstance(state.get("intent_json"), str):
        raise OrderConflictError("publication intent is missing")
    from dsnnml.service.s3_publication_retry import origin

    source_id = origin(repository, expected)["run"]["job_id"]
    intent = load_publication_intent(
        state["intent_json"].encode("utf-8"), checksum=state.get("intent_checksum"), config=config,
        source_root=repository.jobs_dir.absolute() / source_id, source_run_id=source_id, order_id=order_id,
        order_checksum="sha256:" + hashlib.sha256(_json(order).encode("utf-8")).hexdigest(),
    )
    validate_state(state, intent, config)
    return intent


def _check_current(current, expected, intent, config, role, receipt):
    if (current is None or _json(_without_publication(current)) != _json(_without_publication(expected))
            or not _state_precedes(expected["run"][FIELD], current["run"].get(FIELD))):
        raise AuthorityChangedError("publication Run/order changed before fixed-version receipt commit")
    validate_state(current["run"][FIELD], intent, config)
    previous = current["run"][FIELD]["receipts"].get(role)
    if previous is not None and _json(previous) != _json(receipt):
        raise OrderConflictError("publication object version is immutable")
    return previous


def prepare_manifest(repository, *, expected, config):
    """Return exact manifest bytes without writing files, S3 or changing a Run."""
    expected = deepcopy(expected)
    intent = _checked_intent(repository, expected, config)
    receipts = expected["run"][FIELD]["receipts"]
    payload = _manifest_payload(intent, config, receipts)
    current = repository.get_run_with_order(expected["run"]["job_id"])
    _check_current(current, expected, intent, config, "model", receipts["model"])
    return payload


def _verify_readback(store, receipt, cancel_check):
    if cancel_check:
        cancel_check()
    digest, total = hashlib.sha256(), 0
    with store.open_reader(receipt["uri"]) as reader:
        if reader.length != receipt["size_bytes"]:
            raise S3ArtifactStoreError("publication receipt size differs")
        while True:
            if cancel_check:
                cancel_check()
            chunk = reader.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
    if total != receipt["size_bytes"] or "sha256:" + digest.hexdigest() != receipt["checksum"]:
        raise S3ArtifactStoreError("publication receipt bytes differ from original intent")


def record_object(repository, *, expected, config, store, role, uri, cancel_check=None, execution=None):
    """Full GET then atomic receipt append; never PUT/HEAD, train or mark success.

    ``store`` is maintainer-constructed, not request input. This bookkeeping
    operation is not publisher ownership, stop proof or permission to execute.
    Manifest registration rechecks all configured source versions, including replay.
    """
    expected = deepcopy(expected)
    intent = _checked_intent(repository, expected, config)
    if type(store) is not S3RemoteArtifactStore or store.profile != config.profile:
        raise OrderConflictError("publication store must use the approved output profile")
    receipt = _receipt_metadata(intent, config, role, uri, expected["run"][FIELD]["receipts"])
    job_id = expected["run"]["job_id"]
    current = repository.get_run_with_order(job_id)
    _check_current(current, expected, intent, config, role, receipt)
    from dsnnml.service.s3_publication_execution import require_invocation

    require_invocation(repository, current, execution)
    if role == "manifest":
        for object_role in config.roles:
            if object_role == "manifest":
                continue
            _verify_readback(store, expected["run"][FIELD]["receipts"][object_role], cancel_check)
    _verify_readback(store, receipt, cancel_check)
    _checked_intent(repository, expected, config)
    if cancel_check:
        cancel_check()
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, job_id)
        previous = _check_current(current, expected, intent, config, role, receipt)
        require_invocation(repository, current, execution)
        from dsnnml.service.s3_publication_retry import ancestors

        ancestors(repository, current, connection=connection)
        if previous is not None:
            return current["run"], True
        updated = deepcopy(current["run"])
        updated[FIELD]["receipts"][role] = receipt
        connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                           (_json(updated), _utc_now(), job_id))
        return updated, False
