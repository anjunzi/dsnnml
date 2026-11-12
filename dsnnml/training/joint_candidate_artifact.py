"""Validated inherited Joint inference publication, not progress or admission."""

import math
from copy import deepcopy

import torch

from dsnnml.models.joint_temporal import JointTemporalField
from dsnnml.training.joint_candidate import JointCandidateFit
from dsnnml.training.joint_candidate_identity import FROZEN_NORMALIZATION, joint_inherited_evidence
from dsnnml.training.temporal_field_artifact import (
    JOINT_CANDIDATE_SCHEMA,
    _final_payload,
    _save_payload,
)
from dsnnml.training.temporal_field_training import TemporalFieldFit


def save_joint_candidate(result, parent, parent_evidence, data, path, *, node_id, execution_fingerprint):
    """Validate everything before atomic replace in a caller-owned destination.

    A validated service parent and frozen recipe are required from the caller.
    This checks numerical inheritance/data binding, not parent Run ownership.
    There is no optimizer/progress in this inference artifact. Reuse the digest-
    checking load_temporal_field_model reader; arbitrary uploads are unsupported.
    """
    if not isinstance(result, JointCandidateFit) or type(result.model) is not JointTemporalField:
        raise ValueError("joint candidate publication requires an inherited Joint fit")
    evidence = joint_inherited_evidence(parent, parent_evidence, data)
    model, source = result.model, parent.model
    if (result.dataset_fingerprint != evidence["dataset_fingerprint"]
            or result.parent_identity != evidence["frozen_parent"]["parent_identity"]
            or result.normalization_policy != FROZEN_NORMALIZATION
            or model.sequence_length != source.sequence_length or model.decoder_hidden != source.decoder_hidden
            or vars(model.network.config) != vars(source.network.config)
            or vars(model.pod.config) != vars(source.pod.config)):
        raise ValueError("joint candidate data, parent or architecture changed before publication")
    fixed, actual = dict(source.named_buffers()), dict(model.named_buffers())
    if set(fixed) != set(actual) or any(not torch.equal(value.detach().cpu(), actual[key].detach().cpu())
                                      for key, value in fixed.items()):
        raise ValueError("joint candidate changed frozen parent buffers")
    initial, trained = dict(source.named_parameters()), dict(model.named_parameters())
    if set(initial) != set(trained) or any(initial[key].shape != trained[key].shape for key in initial):
        raise ValueError("joint candidate network parameter layout changed")
    updates = {prefix: sum(float((trained[key].detach().cpu() - value.detach().cpu()).double().square().sum())
        for key, value in initial.items() if key.startswith(prefix + ".")) ** .5
        for prefix in ("network", "residual_decoder")}
    if (not isinstance(result.parameter_update_l2, dict) or set(result.parameter_update_l2) != set(updates)
            or any(type(result.parameter_update_l2[key]) not in (int, float)
                   or not math.isfinite(result.parameter_update_l2[key])
                   or result.parameter_update_l2[key] != value for key, value in updates.items())):
        raise ValueError("joint candidate update report differs from its parent-relative weights")
    report = deepcopy(parent.pod_report)
    report["joint"] = {"loss": "train_scaled_physical_field_mse", "frozen": ["PODReducer"],
        "trainable": ["LSTMBlackbox", "residual_decoder"], "optimizer": "Adam_shared", "parameter_update_l2": updates}
    fit = TemporalFieldFit(model, result.history, result.best_epoch, parent.basis_identity, report,
        parent.field_variables, parent.point_ids, parent.time_step, evidence["source_identity"])
    payload = _final_payload(fit, node_id=node_id, execution_fingerprint=execution_fingerprint)
    payload.update(schema=JOINT_CANDIDATE_SCHEMA, training_evidence=evidence)
    from dsnnml.service.joint_snapshot import validate_joint_snapshot

    validate_joint_snapshot(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    return _save_payload(payload, path)
