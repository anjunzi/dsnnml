"""Service-owned CNN order binding for read-only drift evidence."""

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_candidate_review import _saved_order
from dsnnml.service.online_drift import _digest
from dsnnml.service.online_parent_observation import _snapshot
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError, bind_cnn_drift_isolated


def assess_parent_drift(manager, job_id, body):
    """Select reference data/parameters from saved parent, never from request."""
    initial = _snapshot(manager, job_id)
    try:
        if set(body) != {"drift", "inputs", "feature_mapping"}:
            raise ValueError("parent drift request fields mismatch")
        order, node = _saved_order(manager, job_id)
        request = dict(body, parameters=node["parameters"],
            reference_data=order["data_bindings"][node["node_id"] + ".training_data"])
        report = bind_cnn_drift_isolated(request)
        if _snapshot(manager, job_id) != initial or _saved_order(manager, job_id)[0] != order:
            raise CandidateParentError("ONLINE_PARENT_CHANGED", "漂移评估期间父来源发生变化。", 409)
    except (CandidateParentError, ProjectionEvaluationError):
        raise
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise CandidateParentError("ONLINE_PARENT_DRIFT_INVALID", "漂移要求独立CNN固定父订单、训练数据清单和一致输入映射。", 422) from exc
    result = {"contract": "online-parent-bound-cnn-drift-v1", "binding_report": report,
        "parent_binding": {**initial, "verified": True,
            "scope": "service_parent_order_parameters_and_training_data_reference",
            "parent_order_sha256": _digest(order)},
        "physical_units_verified": False, "sample_provenance_verified": False,
        "execution_authorized": False, "created_jobs": 0, "auto_publish": False}
    result["assessment_identity_sha256"] = _digest(result)
    return result
