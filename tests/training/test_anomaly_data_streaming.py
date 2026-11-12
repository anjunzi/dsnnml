from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest

from dsnnml._paths import io_path
from dsnnml.training.anomaly_data import (
    AnomalyDatasetError,
    load_anomaly_dataset,
    open_anomaly_dataset,
)


def _arrays(dtype=np.float32, fortran=False):
    rng = np.random.default_rng(51)
    arrays = {
        "train_windows": rng.normal(size=(19, 7, 3)).astype(dtype),
        "calibration_windows": rng.normal(size=(5, 7, 3)).astype(dtype),
        "test_windows": rng.normal(size=(6, 7, 3)).astype(dtype),
        "test_labels": np.array([0, 1, 0, 0, 1, 0], dtype=np.int64),
    }
    if fortran:
        arrays = {name: np.asfortranarray(value) for name, value in arrays.items()}
    return arrays


def _save(tmp_path, arrays, compressed=True):
    path = tmp_path / "windows.npz"
    (np.savez_compressed if compressed else np.savez)(path, **arrays)
    return path


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("fortran", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("long_path", [False, True])
def test_disk_reader_matches_memory_reader_and_closes_maps(tmp_path, dtype, fortran, compressed, long_path):
    path = _save(tmp_path, _arrays(dtype, fortran), compressed)
    expected = load_anomaly_dataset(path)
    workspace = tmp_path / "scratch"
    if long_path:
        workspace = workspace / ("a" * 100) / ("b" * 100)
    sentinel = io_path(workspace / "keep.txt")
    io_path(workspace).mkdir(parents=True)
    sentinel.write_text("unrelated", encoding="utf-8")
    mappings = []
    with open_anomaly_dataset(path, workspace=workspace) as actual:
        assert (actual.seq_len, actual.n_sensors) == (7, 3)
        for name in ("train_windows", "calibration_windows", "test_windows", "test_labels"):
            value = getattr(actual, name)
            assert isinstance(value, np.memmap)
            assert value.flags.c_contiguous
            assert not value.flags.writeable
            np.testing.assert_array_equal(value, getattr(expected, name))
            mappings.append(value._mmap)
    assert all(mapping.closed for mapping in mappings)
    assert list(io_path(workspace).iterdir()) == [sentinel]
    assert path.exists()


@pytest.mark.parametrize("batch_size", [1, 3, 19, 100])
def test_training_statistics_match_population_moments_and_ignore_holdouts(tmp_path, batch_size):
    arrays = _arrays()
    arrays["train_windows"][:, :, 0] = 10
    arrays["train_windows"][:, :, 1] *= 1e-8
    arrays["calibration_windows"] += 10000
    arrays["test_windows"] -= 10000
    path = _save(tmp_path, arrays)
    with open_anomaly_dataset(path, workspace=tmp_path / "scratch") as data:
        mean, scale = data.training_statistics(batch_size)
    reference = arrays["train_windows"].astype(np.float64)
    std = reference.std(axis=(0, 1))
    np.testing.assert_allclose(mean, reference.mean(axis=(0, 1)), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(scale, np.where(std < 1e-6, 1, std), rtol=1e-6)
    assert mean.dtype == scale.dtype == np.float32


@pytest.mark.parametrize("member,replacement", [
    ("train_windows", np.zeros((1, 7, 3))),
    ("calibration_windows", np.zeros((2, 6, 3))),
    ("train_windows", np.ones((19, 7, 3), dtype=bool)),
    ("train_windows", np.ones((19, 7, 3), dtype=complex)),
    ("train_windows", np.full((19, 7, 3), np.inf)),
    ("train_windows", np.full((19, 7, 3), 1e100)),
    ("test_labels", np.zeros(6)),
    ("test_labels", np.array([0, 1, 0, 0, np.nan, 0])),
    ("test_labels", np.array([0, 1, 0, 0, 1.5, 0])),
])
def test_disk_reader_contract_errors_match_memory_reader(tmp_path, member, replacement):
    arrays = _arrays()
    arrays[member] = replacement
    path = _save(tmp_path, arrays)
    with pytest.raises(AnomalyDatasetError) as expected:
        load_anomaly_dataset(path)
    workspace = tmp_path / "scratch"
    with pytest.raises(AnomalyDatasetError) as actual:
        with open_anomaly_dataset(path, workspace=workspace):
            pytest.fail("invalid data must not be yielded")
    assert actual.value.code == expected.value.code
    assert not list(workspace.iterdir())


def test_disk_reader_ignores_unrequested_paths_and_rejects_duplicates(tmp_path):
    path = _save(tmp_path, _arrays())
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("../escaped.npy", b"not an array")
    workspace = tmp_path / "scratch"
    with open_anomaly_dataset(path, workspace=workspace):
        assert not (tmp_path / "escaped.npy").exists()
    content = io.BytesIO()
    np.save(content, _arrays()["train_windows"])
    with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning):
        archive.writestr("train_windows.npy", content.getvalue())
    with pytest.raises(AnomalyDatasetError, match="duplicate"):
        load_anomaly_dataset(path)
    with pytest.raises(AnomalyDatasetError, match="duplicate"):
        with open_anomaly_dataset(path, workspace=workspace):
            pytest.fail("duplicate required members must not be accepted")
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("when", ["extract", "statistics", "consumer"])
@pytest.mark.parametrize("long_path", [False, True])
def test_disk_reader_cleans_up_on_cancellation_or_consumer_failure(tmp_path, when, long_path):
    path = _save(tmp_path, _arrays(np.float64))
    workspace = tmp_path / "scratch"
    if long_path:
        workspace = workspace / ("a" * 100) / ("b" * 100)

    class Cancelled(RuntimeError):
        pass

    def cancel():
        raise Cancelled("stop")

    with pytest.raises(Cancelled):
        with open_anomaly_dataset(
            path, workspace=workspace,
            cancellation_check=cancel if when == "extract" else None,
        ) as data:
            if when == "statistics":
                data.training_statistics(batch_size=1, cancellation_check=cancel)
            cancel()
    assert not list(io_path(workspace).iterdir())


def test_disk_reader_checks_available_disk_before_extracting(tmp_path, monkeypatch):
    from collections import namedtuple

    from dsnnml.training import anomaly_data

    path = _save(tmp_path, _arrays())
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(anomaly_data.shutil, "disk_usage", lambda _: usage(1, 1, 0))
    workspace = tmp_path / "scratch"
    with pytest.raises(AnomalyDatasetError, match="insufficient temporary disk space"):
        with open_anomaly_dataset(path, workspace=workspace):
            pytest.fail("no free space")
    assert not list(workspace.iterdir())


def test_disk_reader_never_asks_numpy_to_eager_load_archive(tmp_path, monkeypatch):
    path = _save(tmp_path, _arrays())
    original = np.load
    calls = []

    def checked_load(path, **kwargs):
        assert str(path).endswith(".npy")
        assert kwargs == {"mmap_mode": "r", "allow_pickle": False}
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(np, "load", checked_load)
    with open_anomaly_dataset(path, workspace=tmp_path / "scratch") as data:
        assert len(data.train_windows) == 19
    assert len(calls) == 4


@pytest.mark.parametrize("malformed", ["nested_zip", "truncated_npy", "pickle_array"])
def test_invalid_npy_payload_closes_open_handles_before_cleanup(tmp_path, malformed):
    path = tmp_path / "malformed.npz"
    content = io.BytesIO()
    if malformed == "nested_zip":
        np.savez(content, data=np.arange(5))
    elif malformed == "truncated_npy":
        content.write(b"\x93NUMPY\x01\x00\x10")
    else:
        np.save(content, np.array([{}, {}], dtype=object))
    with zipfile.ZipFile(path, "w") as archive:
        for name, array in _arrays().items():
            member = io.BytesIO()
            np.save(member, array)
            archive.writestr(
                name + ".npy", content.getvalue() if name == "train_windows" else member.getvalue()
            )
    workspace = tmp_path / "scratch"
    with pytest.raises(AnomalyDatasetError) as error:
        with open_anomaly_dataset(path, workspace=workspace):
            pytest.fail("invalid NPY member")
    assert error.value.code == "DATASET_ARTIFACT_UNREADABLE"
    assert not list(workspace.iterdir())
