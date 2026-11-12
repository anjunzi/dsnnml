import pytest

from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.service.dataset_validation import CONTRACT_IDS, validate_dataset_artifact
from dsnnml.service.node_executor_policy import PROCESS_CAPABLE_COMPONENTS
from tests.domain.test_modal_production import graph
from tests.service.test_modal_dataset import artifact


def test_modal_preflight_uses_same_fixed_data_contract(tmp_path):
    ref = artifact(tmp_path)
    before = (tmp_path / "modal.npz").read_bytes()
    report = validate_dataset_artifact("modal-supervision-npz-v1", ref, {"n_low": 1})
    assert report.valid
    assert report.artifact_checksum == ref["checksum"]
    assert report.observed["partition_sizes"] == {
        "train_rows": 2, "validation_rows": 2, "holdout_rows": 2}
    assert not report.observed["pod_fit_partition_verified"]
    assert not report.observed["physical_stability_verified"]
    assert any(item.code == "MODAL_SOURCE_NOT_CERTIFIED" for item in report.findings)
    assert (tmp_path / "modal.npz").read_bytes() == before
    assert "modal-supervision-npz-v1" in CONTRACT_IDS
    assert "ModalTruncationCompensator" in PROCESS_CAPABLE_COMPONENTS


@pytest.mark.parametrize("parameters", [{}, {"n_low": True}, {"n_low": 1, "hpo": {}}])
def test_modal_preflight_rejects_parameters_before_file_read(parameters):
    result = validate_dataset_artifact("modal-supervision-npz-v1", {}, parameters)
    assert not result.valid
    assert result.findings[0].code == "DATASET_VALIDATION_PARAMETER_INVALID"


def test_modal_preflight_rejects_changed_source(tmp_path):
    ref = artifact(tmp_path)
    ref["checksum"] = "sha256:" + "0" * 64
    result = validate_dataset_artifact("modal-supervision-npz-v1", ref, {"n_low": 1})
    assert not result.valid
    assert result.findings[0].code == "DATASET_ARTIFACT_UNREADABLE"


@pytest.mark.parametrize("device", ["gpu", "cuda", "cuda:0", "auto"])
def test_modal_device_rejected_statically(device):
    with pytest.raises(ComputeDeviceError) as caught:
        ensure_candidate_device(graph(), device)
    assert caught.value.code == "COMPUTE_DEVICE_UNSUPPORTED"


def test_modal_cpu_admitted():
    ensure_candidate_device(graph(), "cpu")
