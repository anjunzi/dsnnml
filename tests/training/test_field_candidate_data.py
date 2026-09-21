import io
import zipfile

import numpy as np
import pytest

from dsnnml.training.field_candidate_data import load_field_candidate_data
from tests.training.test_field_candidate_identity import data, fingerprint


def load(path, **kwargs):
    return load_field_candidate_data(path, sequence_length=3, stride=5,
                                     condition_variables=["a", "b"], field_variables=["pressure"], **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f4", ">f8"])
@pytest.mark.parametrize("compressed", [False, True])
def test_canonical_identity_and_readonly_arrays(tmp_path, dtype, compressed):
    path = tmp_path / "data.npz"
    original = data()
    save = np.savez_compressed if compressed else np.savez
    save(path, **{name: value.astype(dtype) for name, value in original.items()})
    arrays, identity = load(path)
    assert identity == fingerprint(original)
    for name, value in arrays.items():
        assert value.dtype == np.float32 and value.flags.c_contiguous and not value.flags.writeable
        np.testing.assert_array_equal(value, original[name])


@pytest.mark.parametrize("problem", ["extra", "missing", "integer", "object", "rank", "empty", "nan", "overflow"])
def test_bad_files_rejected(tmp_path, problem):
    arrays = data()
    if problem == "extra":
        arrays["unexpected"] = np.ones((2, 2), dtype=np.float32)
    elif problem == "missing":
        del arrays["conditions"]
    elif problem == "integer":
        arrays["conditions"] = arrays["conditions"].astype(np.int32)
    elif problem == "object":
        arrays["conditions"] = arrays["conditions"].astype(object)
    elif problem == "rank":
        arrays["conditions"] = arrays["conditions"].reshape(-1)
    elif problem == "empty":
        arrays["conditions"] = arrays["conditions"][:0]
    else:
        arrays["conditions"] = arrays["conditions"].astype(np.float64)
        arrays["conditions"][0, 0] = np.nan if problem == "nan" else 1e100
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        load(path)


def test_duplicate_members_rejected_before_allocation(tmp_path, monkeypatch):
    path = tmp_path / "duplicate.npz"
    np.savez(path, **data())
    with zipfile.ZipFile(path, "a") as archive:
        with pytest.warns(UserWarning):
            archive.writestr("conditions.npy", archive.read("conditions.npy"))
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("allocated invalid archive"))
    with pytest.raises(ValueError, match="duplicates"):
        load(path)


@pytest.mark.parametrize("shape", [(40, 2), (2**40, 2)])
def test_header_byte_count_checked_before_allocation(tmp_path, monkeypatch, shape):
    path = tmp_path / "bad-size.npz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in data().items():
            stream = io.BytesIO()
            if name == "conditions":
                np.lib.format.write_array_header_1_0(stream, {"descr": "<f4", "fortran_order": False, "shape": shape})
            else:
                np.lib.format.write_array(stream, value, allow_pickle=False)
            archive.writestr(name + ".npy", stream.getvalue())
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("allocated invalid archive"))
    with pytest.raises(ValueError, match="allocation"):
        load(path)


def test_budget_and_cancellation(tmp_path, monkeypatch):
    import dsnnml.training.field_candidate_data as module

    path = tmp_path / "budget.npz"
    np.savez_compressed(path, **data())
    monkeypatch.setattr(module, "MAX_FIELD_BYTES", 1)
    with pytest.raises(ValueError, match="bounded"):
        load(path)
    monkeypatch.setattr(module, "MAX_FIELD_BYTES", 64 * 1024 * 1024)

    def cancel():
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        load(path, check=cancel)


def test_uncompressed_budget_checked_before_allocation(tmp_path, monkeypatch):
    import dsnnml.training.field_candidate_data as module

    path = tmp_path / "compressed.npz"
    arrays = data()
    arrays["conditions"] = np.zeros((4000, 2), dtype=np.float32)
    np.savez_compressed(path, **arrays)
    monkeypatch.setattr(module, "MAX_FIELD_BYTES", path.stat().st_size + 1)
    monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("allocated invalid archive"))
    with pytest.raises(ValueError, match="uncompressed budget"):
        load(path)
