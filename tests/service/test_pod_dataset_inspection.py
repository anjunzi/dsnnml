"""Bounded single-file inspection; no model construction or public admission."""

import copy
import json

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_dataset_inspection import POD_DATASET_CONTRACTS, inspect_pod_dataset


def fixture_values(contract):
    axes = dict(states=[dict(name="x0", unit="K"), dict(name="x1", unit="K")],
                controls=[dict(name="u", unit="W")], outputs=[dict(name="y", unit="K")])
    meta = dict(contract_id=contract, coordinate_frame="grid", states=axes["states"])
    if contract.endswith("basis-v1"):
        arrays = dict(basis=np.array([[1.], [0.]]), mean=np.zeros(2))
        if contract == "pod-identification-basis-v1":
            meta["fit_group_ids"] = ["experiment-train"]
    elif contract == "pod-continuous-source-v1":
        arrays = dict(A=np.eye(2), B=np.ones((2, 1)), C=np.ones((1, 2)), D=np.zeros((1, 1)))
        meta.update(axes)
    else:
        meta.update(axes, time_unit="s", control_hold="zero_order", output_alignment="interval_start")
        arrays = dict(controls=np.ones((3, 1)), times_seconds=np.arange(4) * .25)
        if contract == "pod-identification-trajectory-v1":
            arrays.update(states=np.ones((4, 2)), outputs=np.ones((3, 1)))
            meta.update(group_id="experiment-train", role="training")
        else:
            arrays.update(initial_state=np.ones(2), reference_states=np.ones((4, 2)),
                          reference_outputs=np.ones((3, 1)))
            meta["projection_sha256"] = "0" * 64
    return arrays, meta


def materialize(tmp_path, contract, *, fault=None):
    arrays, meta = fixture_values(contract)
    if fault is not None:
        fault(arrays, meta)
    path = tmp_path / "input.npz"
    np.savez(path, **arrays)
    return ArtifactRef.from_local_file("pinned", path, kind="dataset", format="npz", metadata=meta).to_dict()


@pytest.fixture(autouse=True)
def forbid_numerical_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("file inspection must not construct, project, fit or evaluate a model")

    monkeypatch.setattr("dsnnml.models.reduction.pod.PODReducer.__init__", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.pod_projection.project_pod_lti", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.pod_identification.identify_pod_dynamics", forbidden)


@pytest.mark.parametrize("contract", POD_DATASET_CONTRACTS)
def test_inspection_preserves_bytes_and_declares_only_single_file_coverage(tmp_path, contract):
    ref = materialize(tmp_path, contract)
    original = copy.deepcopy(ref)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    report = inspect_pod_dataset(contract, ref, sample_period_seconds=.25)
    assert report["single_file_verified"] is True
    assert report["artifact_checksum"] == ref["checksum"]
    assert report["task_dimensions"]["states"] == 2
    assert report["sampling_period_verified"] is contract.endswith("trajectory-v1")
    for key in ("cross_file_consistency_verified", "numerical_admission_verified",
                "projection_artifact_identity_verified", "physical_provenance_verified"):
        assert report[key] is False
    assert str(tmp_path) not in json.dumps(report, allow_nan=False)
    assert ref == original
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


@pytest.mark.parametrize("contract", POD_DATASET_CONTRACTS)
@pytest.mark.parametrize("fault", ["checksum", "remote", "extra_metadata", "wrong_coordinates", "nonfinite"])
def test_corrupt_or_misdeclared_files_rejected(tmp_path, contract, fault):
    def alter(arrays, meta):
        if fault == "extra_metadata":
            meta["approved"] = True
        elif fault == "wrong_coordinates":
            meta["states"] = meta["states"][:1]
        elif fault == "nonfinite":
            next(iter(arrays.values())).flat[0] = np.nan

    ref = materialize(tmp_path, contract, fault=alter)
    if fault == "checksum":
        ref["checksum"] = "sha256:" + "0" * 64
    elif fault == "remote":
        ref["uri"] = "https://example.invalid/input.npz"
    with pytest.raises(ValueError):
        inspect_pod_dataset(contract, ref, sample_period_seconds=.25)


@pytest.mark.parametrize("contract", POD_DATASET_CONTRACTS)
def test_same_rank_inconsistent_axes_are_rejected(tmp_path, contract):
    def alter(arrays, meta):
        if "basis" in arrays:
            arrays["mean"] = np.zeros(3)
        elif "A" in arrays:
            arrays["A"] = np.ones((2, 3))
        else:
            arrays["times_seconds"] = np.arange(3) * .25

    ref = materialize(tmp_path, contract, fault=alter)
    with pytest.raises(ValueError):
        inspect_pod_dataset(contract, ref, sample_period_seconds=.25)


@pytest.mark.parametrize("contract", ["pod-projection-trajectory-v1", "pod-identification-trajectory-v1"])
@pytest.mark.parametrize("period", [None, True, 0, -1, float("nan"), float("inf"), 10 ** 400, .5])
def test_explicit_matching_finite_sampling_period_required(tmp_path, contract, period):
    ref = materialize(tmp_path, contract)
    with pytest.raises(ValueError):
        inspect_pod_dataset(contract, ref, sample_period_seconds=period)


@pytest.mark.parametrize("contract,fault", [
    ("pod-identification-basis-v1", "group_empty"),
    ("pod-identification-basis-v1", "group_duplicate"),
    ("pod-identification-trajectory-v1", "role"),
    ("pod-projection-trajectory-v1", "digest"),
    ("pod-projection-trajectory-v1", "initial"),
    ("pod-identification-trajectory-v1", "time"),
    ("pod-projection-trajectory-v1", "time_unit"),
])
def test_specialized_metadata_and_alignment(tmp_path, contract, fault):
    def alter(arrays, meta):
        if fault == "group_empty":
            meta["fit_group_ids"] = []
        elif fault == "group_duplicate":
            meta["fit_group_ids"] *= 2
        elif fault == "role":
            meta["role"] = "test"
        elif fault == "digest":
            meta["projection_sha256"] = "not-a-digest"
        elif fault == "initial":
            arrays["initial_state"][0] = 5
        elif fault == "time":
            arrays["times_seconds"][1] += .1
        else:
            meta["time_unit"] = "ms"

    ref = materialize(tmp_path, contract, fault=alter)
    with pytest.raises(ValueError):
        inspect_pod_dataset(contract, ref, sample_period_seconds=.25)


@pytest.mark.parametrize("contract", ["pod-fixed-basis-v1", "pod-identification-basis-v1"])
def test_nonorthogonal_basis_does_not_gain_numerical_qualification(tmp_path, contract):
    ref = materialize(tmp_path, contract, fault=lambda arrays, meta: arrays["basis"].fill(2))
    report = inspect_pod_dataset(contract, ref)
    assert report["single_file_verified"] and not report["numerical_admission_verified"]


@pytest.mark.parametrize("fault", ["object", "compressed", "budget", "extra_member"])
def test_existing_storage_guards_are_reused(tmp_path, monkeypatch, fault):
    import dsnnml.service.pod_dataset_inspection as module

    contract = "pod-fixed-basis-v1"
    arrays, meta = fixture_values(contract)
    if fault == "object":
        arrays["basis"] = np.array([[object()], [object()]], dtype=object)
    elif fault == "extra_member":
        arrays["extra"] = np.ones(1)
    elif fault == "budget":
        original = module.npz_spec
        monkeypatch.setattr(module, "npz_spec", lambda value: {**original(value), "element_limit": 1})
    path = tmp_path / "storage.npz"
    (np.savez_compressed if fault == "compressed" else np.savez)(path, **arrays)
    ref = ArtifactRef.from_local_file("storage", path, kind="dataset", format="npz", metadata=meta).to_dict()
    with pytest.raises(ValueError):
        inspect_pod_dataset(contract, ref)


def test_unknown_contract_rejected_without_reading(monkeypatch):
    monkeypatch.setattr("dsnnml.service.pod_dataset_inspection._read", lambda *args: pytest.fail("unexpected read"))
    with pytest.raises(ValueError):
        inspect_pod_dataset("unknown", {})


def test_public_contracts_require_real_file_inspection():
    from importlib import resources

    from dsnnml.service.dataset_validation import CONTRACT_IDS, validate_dataset_artifact

    catalog = json.loads(resources.read_text("dsnnml.domain", "dataset-contracts.json", encoding="utf-8"))
    assert set(POD_DATASET_CONTRACTS) <= set(CONTRACT_IDS)
    assert set(POD_DATASET_CONTRACTS) <= {row["contract_id"] for row in catalog["contracts"]}
    for contract in POD_DATASET_CONTRACTS:
        report = validate_dataset_artifact(contract, {}, {"sample_period_seconds": .25}).to_dict()
        assert not report["valid"]
        assert report["findings"][0]["code"] == "POD_DATASET_INVALID"
