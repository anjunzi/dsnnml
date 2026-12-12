"""One bounded numerical batch for POD and training ancestry, without stop grants."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _canonical
from dsnnml.service.temporal_trained_import import EVIDENCE


def _identity(order, jobs_dir, records, pretraining=None, imports=None):
    """Immutable request fields; deliberately does not observe files or grant trust."""
    from dsnnml.service.s3_temporal_recovery import (
        FIELD,
        PRETRAINING_FIELD,
        TRAINING_FIELD,
    )
    keys = {"job_id", "order_id", "status", "device", "execution_mode", "source_job_id",
            "root_job_id", "attempt", FIELD, TRAINING_FIELD, PRETRAINING_FIELD}
    # Do not send launch nonces, process inventories or maintainer credentials
    # to a numerical worker. The caller owns their independent validation.
    selected = [{"order": record["order"], "run": {key: value for key, value in record["run"].items() if key in keys}}
                for record in records]
    return {"order": order, "jobs_dir": str(Path(jobs_dir).absolute()), "records": selected,
            **({EVIDENCE: imports} if imports else {}),
            **({"pretraining_ancestor": pretraining} if pretraining is not None else {})}


def _request(order, jobs_dir, records, pretraining=None, imports=None):
    from dsnnml.service.s3_temporal_recovery import _read_lineage, _training_contexts
    from dsnnml.service.temporal_checkpoint_validation import inspection_body

    inspected = _read_lineage(order, jobs_dir, records, numerical=False, pretraining=pretraining, imports=imports)
    contexts = _training_contexts(order, jobs_dir, records, inspected)
    return {**_identity(order, jobs_dir, records, pretraining, imports),
            "pod_stages": [item[1] for item in inspected if item[3] is not None],
            "training_requests": [inspection_body(context) for context in contexts]}


def inspect_lineage_worker(body):
    from dsnnml.service.s3_temporal_recovery import _inspect_lineage

    keys = {"order", "jobs_dir", "records", "pod_stages", "training_requests"}
    if type(body) is not dict or set(body) - {"pretraining_ancestor", EVIDENCE} != keys:
        raise ValueError("temporal lineage request fields differ")
    phase = body.get("pretraining_ancestor")
    imports = body.get(EVIDENCE)
    if _canonical(_request(body["order"], body["jobs_dir"], body["records"], phase, imports)) != _canonical(body):
        raise ValueError("temporal lineage changed before numerical inspection")
    observation = _inspect_lineage(body["order"], body["jobs_dir"], body["records"], include_training=True,
                                   pretraining=phase, imports=imports)
    if _canonical(_request(body["order"], body["jobs_dir"], body["records"], phase, imports)) != _canonical(body):
        raise ValueError("temporal lineage changed after numerical inspection")
    return {"request_sha256": hashlib.sha256(_canonical(body).encode()).hexdigest(), "observation": observation}


def verify_lineage_report(body, report):
    from dsnnml.service.s3_temporal_recovery import _verify_training_ancestry
    from dsnnml.service.temporal_checkpoint_validation import verify_worker_report
    from dsnnml.service.temporal_trained_import import verify_sources

    if (type(report) is not dict or set(report) != {"request_sha256", "observation"}
            or report["request_sha256"] != hashlib.sha256(_canonical(body).encode()).hexdigest()):
        raise ValueError("temporal lineage report request identity invalid")
    observation = report["observation"]
    phase = body.get("pretraining_ancestor")
    imports = body.get(EVIDENCE)
    keys = ({"recovery_authorized", "pod_stages", "training"}
            | ({"pretraining_ancestor"} if phase is not None else set()) | ({EVIDENCE} if imports else set()))
    if (type(observation) is not dict or set(observation) != keys
            or observation["recovery_authorized"] is not False
            or _canonical(observation.get(EVIDENCE)) != _canonical(imports)
            or _canonical(observation.get("pretraining_ancestor")) != _canonical(phase)
            or _canonical(observation["pod_stages"]) != _canonical(body["pod_stages"])
            or type(observation["training"]) is not list
            or len(observation["training"]) != len(body["training_requests"])):
        raise ValueError("temporal lineage report cardinality or POD identity invalid")
    for request, result in zip(body["training_requests"], observation["training"]):
        verify_worker_report(request, result)
    _verify_training_ancestry(body["records"], observation["training"], phase, imports)
    verify_sources(body["records"], observation["pod_stages"], observation["training"], phase, imports)
    if _canonical(_request(body["order"], body["jobs_dir"], body["records"], phase, imports)) != _canonical(body):
        raise ValueError("temporal lineage changed during final byte verification")
    return report


def observe_lineage(order, jobs_dir, records, *, verified_states=None, pretraining=None, _inspector=None, imports=None):
    from dsnnml.service.pod_projection_worker import verify_temporal_lineage_isolated

    cache = {} if verified_states is None else verified_states
    if cache:
        if len(cache) != 1:
            raise ValueError("temporal lineage observation cache is ambiguous")
        key = next(iter(cache))
        body = json.loads(key)
        identity = _identity(order, jobs_dir, records, pretraining, imports)
        if (type(body) is not dict or set(body) != set(identity) | {"pod_stages", "training_requests"}
                or _canonical(body) != key
                or _canonical({name: body[name] for name in identity}) != _canonical(identity)):
            raise ValueError("temporal lineage changed within the same admission observation")
    else:
        body = _request(order, jobs_dir, records, pretraining, imports)
        key = _canonical(body)
    if key not in cache:
        # Only the already-authorized decoder provides a parent-local adapter;
        # ordinary admission retains its independent numerical worker.
        inspect = verify_temporal_lineage_isolated if _inspector is None else _inspector
        cache[key] = deepcopy(inspect(body))
    else:
        # Reuse only the pinned request description, not current file facts.
        # The verifier re-reads every checkpoint and reconstructs _request at
        # the end, including all POD/phase/data bytes and absence checks. Do not
        # repeat that full read before it, or skip its final reconstruction.
        verify_lineage_report(body, cache[key])
    return deepcopy(cache[key]["observation"])
