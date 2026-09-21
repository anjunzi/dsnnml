"""Actual condition/coarse training, fitting and evaluation identities differ."""

import copy

import numpy as np
import pytest

from dsnnml.training.field_candidate_identity import field_candidate_fingerprint


def data():
    return {"conditions": np.arange(80, dtype=np.float32).reshape(40, 2),
            "coarse_fields": np.arange(120, dtype=np.float32).reshape(40, 3),
            "dense_fields": np.arange(160, dtype=np.float32).reshape(40, 4),
            "coarse_coords": np.arange(6, dtype=np.float32).reshape(3, 2),
            "dense_coords": np.arange(8, dtype=np.float32).reshape(4, 2)}


def fingerprint(arrays, **kwargs):
    return field_candidate_fingerprint(arrays, **{"sequence_length": 3, "stride": 5,
        "condition_variables": ["a", "b"], "field_variables": ["pressure"], **kwargs})


def test_deterministic_layout_endianness_and_no_mutation():
    arrays = data()
    before = copy.deepcopy(arrays)
    expected = fingerprint(arrays)
    assert expected == fingerprint({key: np.asfortranarray(value) for key, value in arrays.items()})
    assert expected == fingerprint({key: value.astype(">f4") for key, value in arrays.items()})
    assert all(np.array_equal(arrays[key], before[key]) for key in arrays)
    assert all(len(value) == 64 for key, value in expected.items() if key != "kind")


@pytest.mark.parametrize("name,index", [("dense_fields", 0), ("conditions", 28), ("coarse_fields", 36)])
def test_evaluation_changes_are_not_new_training_or_fit(name, index):
    arrays = data()
    before = fingerprint(arrays)
    arrays[name][index, 0] += 1
    after = fingerprint(arrays)
    assert after["sha256"] != before["sha256"]
    for key in ("training_sha256", "fit_sha256", "spatial_sha256", "split_sha256"):
        assert before[key] == after[key]


@pytest.mark.parametrize("name", ["conditions", "coarse_fields"])
def test_unused_window_gap_changes_fit_but_not_candidate_training(name):
    arrays = data()
    before = fingerprint(arrays)
    arrays[name][3, 0] += 1
    after = fingerprint(arrays)
    assert before["training_sha256"] == after["training_sha256"]
    assert before["fit_sha256"] != after["fit_sha256"]


@pytest.mark.parametrize("name", ["conditions", "coarse_fields"])
def test_actual_training_observation_changes_identity(name):
    arrays = data()
    before = fingerprint(arrays)
    arrays[name][2, 0] += 1
    after = fingerprint(arrays)
    assert before["training_sha256"] != after["training_sha256"]
    assert before["fit_sha256"] != after["fit_sha256"]


@pytest.mark.parametrize("name", ["coarse_coords", "dense_coords"])
def test_coordinate_order_is_frozen_spatial_identity(name):
    arrays = data()
    before = fingerprint(arrays)
    arrays[name] = arrays[name][::-1]
    after = fingerprint(arrays)
    assert before["spatial_sha256"] != after["spatial_sha256"]
    assert before["fit_sha256"] != after["fit_sha256"]
    assert before["training_sha256"] == after["training_sha256"]


@pytest.mark.parametrize("kwargs", [{"sequence_length": True}, {"stride": 0}, {"sequence_length": 7},
    {"condition_variables": ["a", "a"]}, {"field_variables": [" "]}, {"field_variables": ["p", "v"]}])
def test_invalid_contract_rejected(kwargs):
    with pytest.raises(ValueError):
        fingerprint(data(), **kwargs)


@pytest.mark.parametrize("name", ["conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords"])
def test_nonfinite_and_noncanonical_dtype_rejected(name):
    arrays = data()
    arrays[name][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fingerprint(arrays)
    arrays = data()
    arrays[name] = arrays[name].astype(np.float64)
    with pytest.raises(ValueError, match="float32"):
        fingerprint(arrays)


def test_budget_and_cancellation(monkeypatch):
    import dsnnml.training.field_candidate_identity as module

    monkeypatch.setattr(module, "MAX_FIELD_BYTES", 1)
    with pytest.raises(ValueError, match="budget"):
        fingerprint(data())
    monkeypatch.setattr(module, "MAX_FIELD_BYTES", 64 * 1024 * 1024)

    def cancel():
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        fingerprint(data(), check=cancel)


def test_window_budget(monkeypatch):
    import dsnnml.training.field_candidate_identity as module

    monkeypatch.setattr(module, "MAX_FIELD_WINDOWS", 1)
    with pytest.raises(ValueError, match="complete windows"):
        fingerprint(data())


def test_axis_and_window_identity():
    before = fingerprint(data())
    assert before["training_sha256"] != fingerprint(data(), condition_variables=["b", "a"])["training_sha256"]
    assert before["split_sha256"] != fingerprint(data(), stride=1)["split_sha256"]


@pytest.mark.parametrize("problem", ["missing", "extra", "rows", "conditions", "coarse_width", "dense_width", "coords", "rank", "empty"])
def test_array_shape_and_members_rejected(problem):
    arrays = data()
    if problem == "missing":
        del arrays["dense_fields"]
    elif problem == "extra":
        arrays["times"] = np.zeros((40, 1), dtype=np.float32)
    elif problem == "rows":
        arrays["coarse_fields"] = arrays["coarse_fields"][:-1]
    elif problem == "conditions":
        arrays["conditions"] = arrays["conditions"][:, :1]
    elif problem == "coarse_width":
        arrays["coarse_fields"] = arrays["coarse_fields"][:, :2]
    elif problem == "dense_width":
        arrays["dense_fields"] = arrays["dense_fields"][:, :2]
    elif problem == "coords":
        arrays["dense_coords"] = arrays["dense_coords"][:, :1]
    elif problem == "rank":
        arrays["coarse_fields"] = arrays["coarse_fields"].reshape(-1)
    else:
        arrays["coarse_coords"] = arrays["coarse_coords"][:0]
    with pytest.raises(ValueError):
        fingerprint(arrays)


def test_unused_trailing_training_rows_not_mistaken_for_new_windows():
    arrays = data()
    before = fingerprint(arrays, sequence_length=2)
    arrays["conditions"][27, 0] += 1
    after = fingerprint(arrays, sequence_length=2)
    assert before["training_sha256"] == after["training_sha256"]
    assert before["fit_sha256"] != after["fit_sha256"]
