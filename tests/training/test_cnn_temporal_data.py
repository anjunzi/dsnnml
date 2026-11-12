"""Header bounds, chronology and split-local histories without training."""

import copy
import io
import zipfile

import numpy as np
import pytest

from dsnnml.domain.cnn_temporal import temporal_parameters
from dsnnml.training.cnn_temporal_data import load_grid_sequence
from scripts.generate_cnn_temporal_sample import sample_arrays, sample_parameters


def write_data(tmp_path, arrays=None):
    path = tmp_path / "sequence.npz"
    np.savez_compressed(path, **(sample_arrays() if arrays is None else arrays))
    return path


def test_next_target_indices_do_not_cross_split_and_stats_use_only_train_labels(tmp_path):
    params = sample_parameters()
    arrays = sample_arrays()
    path = write_data(tmp_path, arrays)
    before = path.read_bytes()
    data = load_grid_sequence(path, params)
    assert data.report()["window_counts"] == {"train": 6, "validation": 3, "test": 3}
    for name, expected in (("train", list(range(2, 8))), ("validation", [10, 11, 12]), ("test", [15, 16, 17])):
        assert data.target_indices[name].tolist() == expected
        for index, target in enumerate(expected):
            history, label = data.window(name, index)
            np.testing.assert_array_equal(history, arrays["grids"][target-2:target])
            np.testing.assert_array_equal(label, arrays["targets"][target])
            assert data.times[target-1] < data.times[target]
            assert len(set(data.split[target-2:target+1])) == 1
    stats = data.target_statistics()
    arrays["targets"][8:] += 10000
    arrays["targets"][:2] += 10000  # Unused warm-up train labels do not fit stats either.
    changed = load_grid_sequence(write_data(tmp_path, arrays), params)
    for a, b in zip(stats, changed.target_statistics()):
        np.testing.assert_array_equal(a, b)
    assert changed.identity != data.identity
    assert not data.grids.flags.writeable and not data.target_indices["train"].flags.writeable
    assert before != path.read_bytes()  # Only this test's explicit rewrite changed the source.


def test_multiple_trajectories_reset_times_without_crossing_windows(tmp_path):
    arrays = sample_arrays()
    arrays = {key: np.concatenate([value, value]) for key, value in arrays.items()}
    arrays["trajectory_ids"][18:] = 3
    params = sample_parameters()
    params["stride"] = 2
    data = load_grid_sequence(write_data(tmp_path, arrays), params)
    assert data.report()["window_counts"] == {"train": 6, "validation": 4, "test": 4}
    for indices in data.target_indices.values():
        for row in indices:
            assert len(set(data.trajectory_ids[row-2:row+1])) == 1
    with pytest.raises(IndexError):
        data.window("train", -1)


@pytest.mark.parametrize("fault", ["missing", "extra", "nan", "overflow", "object", "bool_split", "id_dtype",
    "negative_id", "id_reappears", "short_segment", "split_backward", "split_unknown", "no_test",
    "duplicate_time", "time_gap", "nan_time", "wrong_grid", "wrong_targets", "fortran"])
def test_invalid_sequence_rejected(tmp_path, fault):
    a = sample_arrays()
    if fault == "missing":
        a.pop("targets")
    elif fault == "extra":
        a["unused"] = np.ones(1)
    elif fault == "nan":
        a["grids"][0, 0, 0, 0] = np.nan
    elif fault == "overflow":
        a["targets"] = a["targets"].astype(np.float64)
        a["targets"][0, 0] = 1e100
    elif fault == "object":
        a["targets"] = a["targets"].astype(object)
    elif fault == "bool_split":
        a["split"] = a["split"].astype(bool)
    elif fault == "id_dtype":
        a["trajectory_ids"] = a["trajectory_ids"].astype(np.float64)
    elif fault == "negative_id":
        a["trajectory_ids"][:] = -1
    elif fault == "id_reappears":
        a["trajectory_ids"][5:9] = 1
    elif fault == "short_segment":
        a["trajectory_ids"][0] = 1
    elif fault == "split_backward":
        a["split"][10:] = 0
    elif fault == "split_unknown":
        a["split"][0] = 3
    elif fault == "no_test":
        a["split"][13:] = 1
    elif fault == "duplicate_time":
        a["times"][5] = a["times"][4]
    elif fault == "time_gap":
        a["times"][5:] += 1
    elif fault == "nan_time":
        a["times"][0] = np.nan
    elif fault == "wrong_grid":
        a["grids"] = a["grids"][:, :1]
    elif fault == "wrong_targets":
        a["targets"] = a["targets"][:, 0]
    else:
        a["grids"] = np.asfortranarray(a["grids"])
    with pytest.raises(ValueError):
        load_grid_sequence(write_data(tmp_path, a), sample_parameters())


@pytest.mark.parametrize("field,value", [("sequence_length", True), ("sequence_length", 1025), ("stride", 0),
    ("sample_period_seconds", 0), ("sample_period_seconds", float("inf")), ("sample_period_seconds", 10**1000), ("grid_height", 1),
    ("input_variables", ["x", "x"]), ("target_variables", [" x"]), ("horizon", 2)])
def test_parameters_fail_closed(field, value):
    params = sample_parameters()
    params[field] = value
    with pytest.raises(ValueError):
        temporal_parameters(params)


@pytest.mark.parametrize("fault", ["duplicate", "allocation", "member_limit", "checksum", "file_limit", "corrupt"])
def test_npz_bounds_and_hash_checked_before_array_allocation(tmp_path, monkeypatch, fault):
    from dsnnml.training import cnn_temporal_data as module

    path = write_data(tmp_path)
    expected = None
    if fault == "duplicate":
        with zipfile.ZipFile(path, "a") as archive:
            with pytest.warns(UserWarning):
                archive.writestr("times.npy", b"duplicate")
    elif fault == "allocation":
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, {"descr": "<f4", "fortran_order": False, "shape": (18, 2, 999999, 999999)})
        files["grids.npy"] = buf.getvalue()
        with zipfile.ZipFile(path, "w") as archive:
            for name, value in files.items():
                archive.writestr(name, value)
    elif fault == "member_limit":
        monkeypatch.setattr(module, "MAX_BYTES", path.stat().st_size + 1)
    elif fault == "checksum":
        expected = "0" * 64
    elif fault == "file_limit":
        monkeypatch.setattr(module, "MAX_BYTES", 1)
    else:
        path.write_bytes(b"not a zip")
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("invalid header allocated arrays"))
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        load_grid_sequence(path, sample_parameters(), expected_sha256=expected)


def test_parameter_identity_owned_and_float_conversion(tmp_path):
    arrays = sample_arrays()
    arrays["grids"] = arrays["grids"].astype(np.float64)
    params = sample_parameters()
    original = copy.deepcopy(params)
    path = write_data(tmp_path, arrays)
    data = load_grid_sequence(path, params)
    assert data.grids.dtype == np.float32 and params == original
    params["input_variables"][0] = "changed"
    assert data.parameters == original
    report = data.report()
    report["parameters"]["sequence_length"] = 999
    assert data.parameters["sequence_length"] == 2
