"""Read-only CNN update evidence; no job creation or release authority."""

import json

from dsnnml.domain.cnn_sample_provenance import SPLITS, check_candidate_samples, sample_manifest
from dsnnml.service.candidate_parent import CandidateParentError, _read_file
from dsnnml.service.candidate_validation import candidate_validation_report
from dsnnml.service.online_parent_observation import _digest, _snapshot, assess_parent_observations
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError


def _saved_order(manager, job_id):
    saved = manager.require_order_snapshot(job_id)
    disk = json.loads(_read_file(manager.order_path(job_id), 8 * 1024 * 1024,
        missing_code="PARENT_ARTIFACT_MISSING"))
    if saved != disk:
        raise ValueError("saved parent order differs from local snapshot")
    nodes = saved["recipe_snapshot"]["nodes"]
    if len(nodes) != 1 or nodes[0]["component"] != "CNNFieldEncoder":
        raise ValueError("online candidate review currently requires standalone CNN")
    return saved, nodes[0]


def declared_update_evidence(parent_ref, parent_parameters, candidate, observation_meta, namespace):
    """IDs only; never equate an ID match with equal inputs/labels or real provenance."""
    assessment = candidate.get("assessment")
    if assessment is None:
        raise ValueError("online candidate review requires retention and adaptation assessments")
    evidence = check_candidate_samples(assessment, candidate["artifact"])
    if evidence["status"] != "declared_ids_disjoint":
        raise ValueError("online candidate review requires all three sample manifests")
    manifests = {role: sample_manifest(ref) for role, ref in assessment.items()}
    manifests["candidate_data"] = sample_manifest(candidate["artifact"])
    if any(m["namespace"] != namespace for m in manifests.values()):
        raise ValueError("observation and candidate namespaces differ")
    locations = {}
    # A window may feed adaptation training or independent new-scenario evaluation.
    for role, split in (("candidate_data", "train"), ("adaptation_data", "test")):
        for index, sample_id in enumerate(manifests[role]["splits"][split]["sample_ids"]):
            locations[sample_id] = {"role": role, "split": split, "row": index}
    ids = observation_meta["sample_ids"]
    if any(sample_id not in locations for sample_id in ids):
        raise ValueError("every observation ID must map to candidate train or adaptation test")
    result = {"scope": "saved_and_supplied_declarations_only", "namespace": namespace,
        "window_id": observation_meta["window_id"],
        "mapping": [{"sample_id": value, **locations[value]} for value in ids],
        "numeric_input_label_equivalence_verified": False, "sample_novelty_verified": False,
        "parent_history": "missing_manifest", "parent_manifest_sha256": None,
        "sample_separation": evidence}
    parent = sample_manifest(parent_ref)
    if parent is None:
        return result
    if parent["namespace"] != namespace:
        raise ValueError("parent sample namespace differs")
    parent_ids = {value for split in SPLITS for value in parent["splits"][split]["sample_ids"]}
    parent_groups = {value for split in SPLITS for value in parent["splits"][split]["group_ids"]}
    for role, splits in (("candidate_data", SPLITS), ("adaptation_data", ("test",))):
        for split in splits:
            rows = manifests[role]["splits"][split]
            if parent_ids.intersection(rows["sample_ids"]) or parent_groups.intersection(rows["group_ids"]):
                raise ValueError("new candidate/adaptation declarations overlap direct parent data")
    # Retention may reuse the parent's held-out test, never its fitted/selected rows.
    retention = manifests["retention_data"]["splits"]["test"]
    for split in ("train", "validation"):
        rows = parent["splits"][split]
        if set(rows["sample_ids"]).intersection(retention["sample_ids"]) or set(rows["group_ids"]).intersection(retention["group_ids"]):
            raise ValueError("retention declarations overlap parent training/selection")
    result.update(parent_manifest_sha256=_digest(parent),
        parent_history="direct_parent_only" if "incremental" in parent_parameters else "fresh_parent_declarations_checked")
    return result


def numeric_mapping_request(body, parameters, mapping):
    return {"inputs": body["cnn_inputs"], "observation": body["observation"],
        "candidate": body["candidate"], "parameters": parameters,
        "mapping": mapping, "namespace": body["observation_namespace"]}


def review_drift_evidence(manager, job_id, body):
    supplied = body.get("input_drift")
    if supplied is None:
        return None
    if body.get("cnn_inputs") is None or _digest(supplied["inputs"]) != _digest(body["cnn_inputs"]):
        raise ValueError("drift must use the exact reviewed CNN input reference")
    current = supplied["drift"]["current"]["metadata"]
    observation = body["observation"]["observations"]["metadata"]
    if current["sample_namespace"] != body["observation_namespace"] or any(
            current[key] != observation[key] for key in (
                "window_id", "sample_ids", "coordinate_frame", "time_origin", "time_unit")):
        raise ValueError("drift current window must match reviewed observation declarations")
    import numpy as np

    from dsnnml.service.online_drift import _load, _source
    from dsnnml.service.online_observation import _arrays, _ref

    times = _load(_source(supplied["drift"]["current"]))["times_seconds"]
    observed = _arrays(_ref(body["observation"]["observations"], "dataset", "npz"), "online-observation-window-v1")
    if not np.array_equal(times, observed["times_seconds"]):
        raise ValueError("drift current times must equal reviewed observation times")
    from dsnnml.service.online_parent_drift import assess_parent_drift

    return assess_parent_drift(manager, job_id, supplied)


def review_candidate(manager, job_id, body):
    initial = _snapshot(manager, job_id)
    try:
        order, node = _saved_order(manager, job_id)
        if (body["candidate"].get("device") or manager.get(job_id).get("device", "cpu")) != "cpu":
            raise ValueError("online candidate review is CPU only")
        parent_ref = order["data_bindings"][node["node_id"] + ".training_data"]
        evidence = declared_update_evidence(parent_ref, node["parameters"], body["candidate"],
            body["observation"]["observations"]["metadata"], body["observation_namespace"])
        from dsnnml.service.online_parent_history import inspect_history, verify_history

        history = inspect_history(manager, job_id, body["candidate"],
            body["observation"]["observations"]["metadata"], body["observation_namespace"])
        observation = assess_parent_observations(manager, job_id, body["observation"])
        validation = None
        numeric_mapping = {"status": "not_provided", "float32_inputs_labels_equal": False,
                           "parent_prediction_reproduced": False}
        if observation["status"] == "evaluated":
            validation = candidate_validation_report(manager.get(job_id), manager.order_path(job_id),
                manager.model_path(job_id), body["candidate"],
                authority_check=manager.joint_parent_authority_guard(manager.get(job_id)))
            if validation["eligible"] and body.get("cnn_inputs") is not None:
                from dsnnml.service.pod_projection_worker import map_cnn_isolated

                numeric_mapping = map_cnn_isolated(numeric_mapping_request(body, node["parameters"], evidence["mapping"]))
        drift_report = review_drift_evidence(manager, job_id, body)
        if _snapshot(manager, job_id) != initial or _saved_order(manager, job_id)[0] != order:
            raise CandidateParentError("ONLINE_PARENT_CHANGED", "候选审查期间父来源发生变化。", 409)
        verify_history(manager, history)
    except (CandidateParentError, ProjectionEvaluationError):
        raise
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        raise CandidateParentError("ONLINE_CANDIDATE_EVIDENCE_INVALID", "候选审查要求一致的CNN父订单、完整样本清单、窗口映射及独立评估声明。", 422) from exc
    status = "review_required"
    if validation is None:
        status = "awaiting_labels"
    elif not validation["eligible"]:
        status = "candidate_validation_failed"
    elif not history["complete_declared_history"]:
        status = "insufficient_parent_history"
    elif not numeric_mapping["float32_inputs_labels_equal"]:
        status = "insufficient_numeric_evidence"
    elif drift_report is not None and drift_report["binding_report"]["drift_report"]["status"] == "insufficient_samples":
        status = "insufficient_drift_evidence"
    report = {"contract": "online-cnn-candidate-review-v1", "status": status,
        "execution_authorized": False, "auto_publish": False, "created_jobs": 0,
        "request_sha256": _digest(body), "parent_order_sha256": _digest(order),
        "observation": observation, "candidate_validation": validation, "declared_evidence": evidence,
        "parent_history": history,
        "numeric_mapping": numeric_mapping,
        "next_action": "explicit_candidate_submission_requires_fresh_validation_and_external_provenance_review"}
    if drift_report is not None:
        report["input_drift"] = drift_report
    report["review_identity_sha256"] = _digest(report)
    return report
