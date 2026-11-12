"""Joint observed-data evidence and future candidate checks, never admission.

Joint scaling clamps both coefficient and physical population std to 1e-6.
Do not label it as ordinary same-grid scaling (small scales replaced by one).
The shared window hasher is reused, not the ordinary candidate's model/loss.
"""

from copy import deepcopy

import numpy as np
import torch

from dsnnml.models.joint_temporal import JointTemporalField
from dsnnml.training.temporal_candidate_identity import (
    MAX_CANDIDATE_WINDOWS,
    temporal_candidate_fingerprint,
    temporal_training_evidence,
    validate_temporal_training_evidence,
)
from dsnnml.training.temporal_field_data import MAX_TEMPORAL_BYTES
from dsnnml.training.temporal_field_training import basis_identity

SCHEMA = "joint-observed-training-v1"
NORMALIZATION = "training_rows_pod_and_physical_population_std_clamp_1e-6"
FROZEN_NORMALIZATION = "frozen_parent_pod_coefficient_and_physical_normalization"
# Recording evidence must not impose candidate preview's 100k-window limit on
# ordinary Joint training. Source byte limits already bound canonical row count.
MAX_EVIDENCE_WINDOWS = MAX_TEMPORAL_BYTES // 12
MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024


def joint_training_evidence(data, *, check=lambda: None):
    evidence = temporal_training_evidence(data, check=check, max_windows=MAX_EVIDENCE_WINDOWS)
    evidence.update(schema=SCHEMA, normalization_policy=NORMALIZATION)
    return evidence


def validate_joint_training_evidence(evidence, *, source_identity, sequence_length):
    if (not isinstance(evidence, dict) or evidence.get("schema") != SCHEMA
            or evidence.get("normalization_policy") not in (NORMALIZATION, FROZEN_NORMALIZATION)):
        raise ValueError("joint snapshot requires its own observed training/scaling evidence")
    # Only structural/hash checks are shared. No parent provenance or scaling
    # policy is inferred from an ordinary temporal snapshot.
    shared = deepcopy(evidence)
    inherited = evidence["normalization_policy"] == FROZEN_NORMALIZATION
    shared.update(schema="same-grid-observed-training-v1",
        normalization_policy="frozen_parent_pod_coefficient_normalization" if inherited
        else "training_rows_pod_coefficients_population_std")
    validate_temporal_training_evidence(shared, source_identity=source_identity,
        sequence_length=sequence_length, max_windows=MAX_EVIDENCE_WINDOWS)
    if inherited and evidence["frozen_parent"]["pod_fit_samples"] > MAX_EVIDENCE_WINDOWS:
        raise ValueError("joint frozen POD fit count exceeds input budget")


def joint_inherited_evidence(parent, evidence, data, *, check=lambda: None):
    """Flat immediate-parent and root-fit evidence, never a new POD fit claim.

    The service must separately establish Run/recipe ownership. Hashes identify
    the producer's inputs; they do not authenticate arbitrary uploaded metadata.
    """
    from dsnnml.training.temporal_candidate_resume import parent_identity

    validate_joint_candidate_data(parent, evidence, data, 1, check=check)
    inherited = joint_training_evidence(data, check=check)
    origin = evidence.get("frozen_parent")
    inherited.update(normalization_policy=FROZEN_NORMALIZATION, frozen_parent={
        "parent_identity": parent_identity(parent, evidence),
        "pod_source_identity": origin["pod_source_identity"] if origin else parent.source_identity,
        "normalization_source_identity": origin["normalization_source_identity"] if origin else parent.source_identity,
        "pod_fit_samples": origin["pod_fit_samples"] if origin else parent.pod_report["n_snapshots"],
    })
    validate_joint_training_evidence(inherited, source_identity=inherited["source_identity"],
        sequence_length=parent.model.sequence_length)
    return inherited


def validate_joint_candidate_data(parent, evidence, data, batch_size, *, check=lambda: None):
    """Read-only compatibility for a strictly validated joint parent.

    File ownership, successful Run, frozen recipe/fractions, device and budget
    admission remain caller responsibilities. No optimizer or fitting occurs.
    The result is a data fingerprint, not permission to submit a candidate.
    """
    if type(parent.model) is not JointTemporalField:
        raise ValueError("joint candidate requires a JointTemporalField parent")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ValueError("invalid joint candidate batch size")
    validate_joint_training_evidence(evidence, source_identity=parent.source_identity,
        sequence_length=parent.model.sequence_length)
    from dsnnml.training.temporal_windows import TemporalWindowPlan

    if any(len(TemporalWindowPlan(**plan)) > MAX_CANDIDATE_WINDOWS
           for plan in evidence["window_plans"].values()):
        raise ValueError("joint parent exceeds candidate window budget")
    identity = temporal_candidate_fingerprint(data, check=check)
    if identity["training_sha256"] == evidence["dataset_fingerprint"]["training_sha256"]:
        raise ValueError("joint candidate requires different actual training observations")
    model = parent.model
    if (tuple(data.field_variables) != parent.field_variables or tuple(data.point_ids) != parent.point_ids
            or not np.isclose(float(data.times[1] - data.times[0]), parent.time_step, rtol=1e-6, atol=0)
            or data.plans["train"].sequence_length != model.sequence_length
            or data.plans["train"].stride != evidence["window_plans"]["train"]["stride"]):
        raise ValueError("joint candidate axes, sampling interval or windows differ from parent")
    if basis_identity(model.pod, field_variables=parent.field_variables,
                      point_ids=parent.point_ids) != parent.basis_identity:
        raise ValueError("joint candidate parent POD has changed")
    for scale in (model.field_scale, model.network.input_std, model.network.output_std):
        if not torch.isfinite(scale).all() or not (scale >= 1e-6).all():
            raise ValueError("invalid frozen joint normalization scale")
    if (not torch.isfinite(model.network.input_mean).all()
            or not torch.equal(model.network.input_mean, model.network.output_mean)
            or not torch.equal(model.network.input_std, model.network.output_std)):
        raise ValueError("joint coefficient normalization must match on both sides")
    actual_batch = min(batch_size, max(len(plan) for plan in data.plans.values()))
    width = model.sequence_length * (model.field_dim + model.pod.config.n_modes
        + 4 * sum(model.network.config.hidden_dims)) + model.decoder_hidden + 3 * model.field_dim
    if actual_batch * width > MAX_ACTIVATION_ELEMENTS:
        raise ValueError("joint candidate activation estimate budget exceeded")
    check()
    return identity
