from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from dsnnml.training.temporal_candidate import fit_temporal_candidate
from dsnnml.training.temporal_field_artifact import (
    load_temporal_field_model,
    save_temporal_candidate,
)
from dsnnml.training.temporal_field_data import load_temporal_field
from tests.service.test_temporal_snapshot import FP, valid_payload  # noqa: F401
from tests.training.test_temporal_candidate import inputs


def candidate_data(tmp_path, count, offset):
    times = np.arange(count, dtype=np.float64) * .1 + 100
    fields = np.stack([np.sin(times), np.cos(times), times * .1], axis=1)[:, :, None].astype(np.float32) + offset
    path = tmp_path / "candidate.npz"
    np.savez(path, times=times, snapshots=fields)
    return load_temporal_field(path, field_variables=["pressure"], point_ids=["a", "b", "c"], sequence_length=3)


def test_two_generations_keep_root_pod_and_scale_origin(tmp_path, valid_payload):  # noqa: F811
    parent, evidence, _ = inputs(tmp_path, valid_payload)
    root_source, root_samples = parent.source_identity, parent.pod_report["n_snapshots"]
    root_state = {k: v.clone() for k, v in parent.model.named_buffers()}
    identities = []
    for generation, count in enumerate((60, 80), 1):
        data = candidate_data(tmp_path, count, generation * .2)
        result = fit_temporal_candidate(parent, evidence, data, epochs=1)
        path = tmp_path / ("candidate-" + str(generation) + ".pt")
        digest = save_temporal_candidate(result, parent, evidence, data, path, node_id="network", execution_fingerprint=FP)
        payload = torch.load(path, weights_only=True, map_location="cpu")
        parent = validate_temporal_snapshot(payload, node_id="network", execution_fingerprint=FP)
        ordinary_loader = load_temporal_field_model(path, sha256=digest, node_id="network", execution_fingerprint=FP)
        evidence = payload["training_evidence"]
        origin = evidence["frozen_parent"]
        identities.append(origin["parent_identity"])
        assert parent.source_identity != root_source
        assert origin["pod_source_identity"] == origin["normalization_source_identity"] == root_source
        assert origin["pod_fit_samples"] == parent.pod_report["n_snapshots"] == root_samples
        assert evidence["window_plans"]["train"]["stop"] == int(count * .7)
        assert "frozen_parent" not in origin  # Flat origin, no recursive history growth.
        for key, value in root_state.items():
            torch.testing.assert_close(dict(parent.model.named_buffers())[key], value, rtol=0, atol=0)
        for key, value in result.model.state_dict().items():
            torch.testing.assert_close(ordinary_loader.model.state_dict()[key], value, rtol=0, atol=0)
    assert identities[0] != identities[1]


@pytest.mark.parametrize("problem", ["data", "scale", "pod", "architecture", "policy", "identity", "parent"])
def test_save_rejection_preserves_existing_artifact(tmp_path, valid_payload, problem):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    result = fit_temporal_candidate(parent, evidence, data, epochs=1)
    path = tmp_path / "candidate.pt"
    save_temporal_candidate(result, parent, evidence, data, path, node_id="network", execution_fingerprint=FP)
    original = path.read_bytes()
    if problem == "data":
        data = replace(data, snapshots=data.snapshots + 1)
    elif problem == "scale":
        result.model.network.input_std.add_(1)
    elif problem == "pod":
        result.model.pod.field_mean.add_(1)
    elif problem == "architecture":
        result.model.sequence_length += 1
    elif problem == "policy":
        result = replace(result, normalization_policy="refitted")
    elif problem == "parent":
        with torch.no_grad():
            next(parent.model.network.parameters()).add_(1)
    else:
        result = replace(result, dataset_fingerprint={})
    with pytest.raises(ValueError):
        save_temporal_candidate(result, parent, evidence, data, path, node_id="network", execution_fingerprint=FP)
    assert path.read_bytes() == original and not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("problem", ["missing", "hash", "count", "report_count", "unknown", "policy"])
def test_frozen_origin_contract_is_strict(tmp_path, valid_payload, problem):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    result = fit_temporal_candidate(parent, evidence, data, epochs=1)
    path = tmp_path / "candidate.pt"
    save_temporal_candidate(result, parent, evidence, data, path, node_id="network", execution_fingerprint=FP)
    payload = deepcopy(torch.load(path, weights_only=True))
    evidence = payload["training_evidence"]
    if problem == "missing":
        del evidence["frozen_parent"]
    elif problem == "hash":
        evidence["frozen_parent"]["parent_identity"] = "bad"
    elif problem == "count":
        evidence["frozen_parent"]["pod_fit_samples"] = True
    elif problem == "report_count":
        evidence["frozen_parent"]["pod_fit_samples"] += 1
    elif problem == "unknown":
        evidence["frozen_parent"]["legacy"] = True
    else:
        evidence["normalization_policy"] = "training_rows_pod_coefficients_population_std"
    with pytest.raises(ValueError):
        validate_temporal_snapshot(payload, node_id="network", execution_fingerprint=FP)
