"""Shared CNN validation, stable byte observation, no training or reservation."""

import copy
import hashlib

import numpy as np
import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service.job_manager import JobManager
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_supervision import prepared


@pytest.mark.parametrize("fault", [None, "checksum", "missing", "nan", "shape", "format", "contract", "changed"])
def test_data_inspection_uses_shared_contract_without_registration(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        path = tmp_path / "data.npz"
        binding = order["data_bindings"]["cnn.training_data"]
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        if fault == "checksum":
            binding["checksum"] = "sha256:" + "0" * 64
        elif fault == "format":
            binding["format"] = "csv"
        elif fault == "contract":
            binding["metadata"]["contract_id"] = "other"
        elif fault in ("missing", "nan", "shape"):
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            if fault == "missing":
                arrays.pop("validation_targets")
            elif fault == "nan":
                arrays["train_grids"].flat[0] = np.nan
            else:
                arrays["train_grids"] = arrays["train_grids"][:, :, :-1, :]
            np.savez(path, **arrays)
        elif fault == "changed":
            from dsnnml.training import cnn_data

            original = cnn_data.load_cnn_dataset

            def change(*args, **kwargs):
                data = original(*args, **kwargs)
                path.write_bytes(path.read_bytes() + b"changed")
                return data

            monkeypatch.setattr(cnn_data, "load_cnn_dataset", change)
        before, files, raw = copy.deepcopy(order), _files(root), path.read_bytes()
        if fault is None:
            result = admission.inspect_data(manager, order)
            assert result["data_validation"] == "observed_valid"
            assert result["dataset_sha256"] == hashlib.sha256(raw).hexdigest()
            assert set(result["split_rows"]) == {"train", "validation", "test"}
            assert all(value > 0 for value in result["split_rows"].values())
            assert not result["data_identity_reserved"] and not result["dispatch_authorized"]
        else:
            with pytest.raises(ValueError):
                admission.inspect_data(manager, order)
        assert order == before and _files(root) == files
        assert not manager._orders.list_runs() and not manager._futures
        if fault != "changed":
            assert path.read_bytes() == raw
    finally:
        manager.shutdown()
