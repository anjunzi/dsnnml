"""Synchronous uploads for a registered Run or publication-only successor.

Internal storage coordination only: not model eligibility, terminal settlement,
HTTP admission or retry authorization. No training/export, subprocesses, remote
deletes or background upload work. The caller supplies the approved S3 store.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_execution import FIELD as EXECUTION_FIELD
from dsnnml.service.s3_publication_execution import require_invocation
from dsnnml.service.s3_publication_receipts import _checked_intent, validate_state
from dsnnml.service.s3_publication_repository import (
    FIELD,
    _json,
    _state_precedes,
    _without_publication,
)


def _publish_pending(repository, *, expected, config, store, execution, cancel_check=None):
    """Only inside the same active publisher; known receipts are GET-only.

    This is not a way to restart a closed invocation or adopt a historical Run.
    A future retry owner must separately qualify source lineage and stop facts.
    """
    expected = deepcopy(expected)
    if type(store) is not S3RemoteArtifactStore or store.profile != config.profile:
        raise OrderConflictError("publication store must use the approved output profile")
    if execution is None or EXECUTION_FIELD not in expected["run"]:
        raise OrderConflictError("publication uploads require a registered active owner")
    intent = _checked_intent(repository, expected, config)
    original = json.loads(intent.payload)
    job_id = expected["run"]["job_id"]

    def guard():
        if cancel_check:
            cancel_check()
        current = repository.get_run_with_order(job_id)
        if (current is None or _json(_without_publication(current)) != _json(_without_publication(expected))
                or not _state_precedes(expected["run"][FIELD], current["run"].get(FIELD))):
            raise AuthorityChangedError("publication Run/order changed during synchronous upload")
        validate_state(current["run"][FIELD], intent, config)
        require_invocation(repository, current, execution)
        from dsnnml.service.s3_publication_retry import ancestors

        ancestors(repository, current)
        return current

    for role in config.roles:
        current = guard()
        _checked_intent(repository, current, config)
        known = current["run"][FIELD]["receipts"].get(role)
        if known is not None:
            uri = known["uri"]
        else:
            key = config.profile.write_prefixes[0] + "publications/" + intent.checksum[7:]
            if role == "manifest":
                key += "/manifest.json"
                payload = repository.publication_manifest(expected=current, config=config)
                checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
                # Only this private, derived <=32KiB temporary file is removed.
                # Model/card and already confirmed remote objects are untouched.
                with TemporaryDirectory(prefix="dsnnml-publication-") as temporary:
                    source = Path(temporary) / "manifest.json"
                    source.write_bytes(payload)
                    uri = store.publish_file(source, "s3://" + config.profile.bucket + "/" + quote(key, safe="/"),
                                             checksum=checksum, cancel_check=guard)
            else:
                key += "/objects/" + ("model.onnx" if role == "model" else role + ".json")
                item = original["objects"][role]
                source = repository.jobs_dir.absolute() / original["source_run_id"] / item["path"]
                uri = store.publish_file(source, "s3://" + config.profile.bucket + "/" + quote(key, safe="/"),
                                         checksum=item["checksum"], cancel_check=guard)
        repository.record_publication_object(expected=current, config=config, store=store, role=role,
                                             uri=uri, cancel_check=guard, execution=execution)
    current = guard()
    _checked_intent(repository, current, config)
    return current["run"]


def publish(repository, *, expected, config, store, cancel_check=None):
    """Register before PUT, preserve partial results, then persist body return.

    All configured receipts still do NOT mean Run success. Service wiring must
    validate the accepted delivery and settle in its owning transaction before exposure.
    The same original invocation cannot be reopened after success or failure.
    """
    expected = deepcopy(expected)
    if type(store) is not S3RemoteArtifactStore or store.profile != config.profile:
        raise OrderConflictError("publication store must use the approved output profile")
    if cancel_check:
        cancel_check()
    with repository.publication_execution(expected=expected, config=config, store=store) as execution:
        current = repository.get_run_with_order(expected["run"]["job_id"])
        _publish_pending(repository, expected=current, config=config, store=store,
                         execution=execution, cancel_check=cancel_check)
    return repository.get_run(expected["run"]["job_id"])
