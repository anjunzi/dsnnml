import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.modal_dataset import load_modal_dataset, train_modal_dataset


def artifact(tmp_path, **changes):
    arrays = dict(basis=np.eye(3), mean=np.zeros(3), snapshots=np.arange(18, dtype=float).reshape(6, 3),
                  train_rows=np.array([0, 1]), validation_rows=np.array([2, 3]), holdout_rows=np.array([4, 5]))
    arrays.update(changes)
    path = tmp_path / "modal.npz"
    np.savez(path, **arrays)
    return ArtifactRef.from_local_file("modal", path, kind="dataset", format="npz", metadata=dict(
        contract_id="modal-supervision-npz-v1", basis_version="basis-1", coordinate_frame="mesh-1",
        fields=[dict(name="f" + str(i), unit="1") for i in range(3)])).to_dict()


def test_fixed_numeric_package_and_no_source_write(tmp_path):
    ref = artifact(tmp_path)
    before = (tmp_path / "modal.npz").read_bytes()
    pod, fields, rows, evidence = load_modal_dataset(ref, n_low=1)
    assert fields.shape == (6, 3) and pod.basis.shape == (3, 3)
    assert rows["train_rows"] == [0, 1]
    assert evidence["checksum"] == ref["checksum"] and not evidence["pod_fit_partition_verified"]
    assert evidence["numeric_identity"]["supervision"]["n_high"] == 2
    assert (tmp_path / "modal.npz").read_bytes() == before


@pytest.mark.parametrize("change", [dict(train_rows=np.array([0., 1.])), dict(mean=np.zeros(2)),
    dict(basis=np.zeros((3, 3))), dict(holdout_rows=np.array([0, 5])),
    dict(snapshots=np.array([[object()]], dtype=object)), dict(extra=np.ones(1))])
def test_invalid_package_rejected(tmp_path, change):
    with pytest.raises(ValueError):
        load_modal_dataset(artifact(tmp_path, **change), n_low=1)


def test_changed_checksum_rejected(tmp_path):
    ref = artifact(tmp_path)
    ref["checksum"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError):
        load_modal_dataset(ref, n_low=1)


@pytest.mark.parametrize("change", [False, True])
def test_executor_adapter_owns_evidence_and_rechecks_file(tmp_path, monkeypatch, change):
    from dsnnml.training import modal_training

    ref = artifact(tmp_path)
    def fit(pod, snapshots, **kwargs):
        assert kwargs["source_evidence"]["checksum"] == ref["checksum"]
        assert kwargs["train_rows"] == [0, 1]
        if change:
            (tmp_path / "modal.npz").write_bytes(b"changed")
        return "model", "result", kwargs["source_evidence"]
    monkeypatch.setattr(modal_training, "fit_modal_compensator", fit)
    if change:
        with pytest.raises(ValueError):
            train_modal_dataset(ref, n_low=1, config=None)
    else:
        assert train_modal_dataset(ref, n_low=1, config=None)[0] == "model"
