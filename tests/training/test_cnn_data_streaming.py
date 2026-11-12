from __future__ import annotations

import io
import zipfile
from collections import namedtuple

import numpy as np
import pytest

from dsnnml._paths import io_path
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.training import cnn_data
from dsnnml.training.cnn_data import CnnDatasetError, load_cnn_dataset, open_cnn_dataset


def _arrays(dtype=np.float32, fortran=False):
    rng = np.random.default_rng(51)
    arrays = {}
    for split, count in (("train", 19), ("validation", 5), ("test", 6)):
        arrays[split + "_grids"] = rng.normal(size=(count, 3, 7, 5)).astype(dtype)
        arrays[split + "_targets"] = rng.normal(size=(count, 2)).astype(dtype)
    return {name: np.asfortranarray(value) if fortran else value for name, value in arrays.items()}


def _save(tmp_path, arrays, compressed=True):
    path = tmp_path / "grids.npz"
    (np.savez_compressed if compressed else np.savez)(path, **arrays)
    return path


@pytest.mark.parametrize("dtype,fortran", [(np.float32, False), (np.float64, True)])
@pytest.mark.parametrize("workspace_length", [222, 290])
@pytest.mark.parametrize("prefixed", [False, True])
def test_long_workspace_preserves_mapped_data_and_cleanup(tmp_path, dtype, fortran, workspace_length, prefixed):
    arrays = _arrays(dtype, fortran)
    source = _save(tmp_path, arrays)
    workspace = tmp_path
    while len(str(workspace)) < workspace_length:
        workspace = workspace / ("x" * min(40, workspace_length - len(str(workspace)) - 1))
    io_path(workspace).mkdir(parents=True)
    sentinel = io_path(workspace) / "keep.txt"
    sentinel.write_text("unrelated", encoding="utf-8")
    mappings = []
    with open_cnn_dataset(source, workspace=io_path(workspace) if prefixed else workspace) as actual:
        for name, expected in arrays.items():
            value = getattr(actual, name)
            assert isinstance(value, np.memmap)
            assert not value.flags.writeable
            np.testing.assert_array_equal(value, expected.astype(np.float32))
            mappings.append(value._mmap)
    assert all(mapping.closed for mapping in mappings)
    assert list(io_path(workspace).iterdir()) == [sentinel]
    assert source.exists()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, ">f4"])
@pytest.mark.parametrize("fortran", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_mapped_reader_matches_owned_arrays_and_closes_resources(tmp_path, dtype, fortran, compressed):
    path = _save(tmp_path, _arrays(dtype, fortran), compressed)
    expected = load_cnn_dataset(path)
    workspace = tmp_path / "scratch"
    workspace.mkdir()
    sentinel = workspace / "keep.txt"
    sentinel.write_text("unrelated", encoding="utf-8")
    mappings = []
    with open_cnn_dataset(path, workspace=workspace) as actual:
        assert (actual.in_channels, actual.n_outputs, actual.grid_height, actual.grid_width) == (3, 2, 7, 5)
        for name in _arrays():
            value = getattr(actual, name)
            assert isinstance(value, np.memmap)
            assert value.dtype == np.float32 and value.flags.c_contiguous
            assert not value.flags.writeable
            np.testing.assert_array_equal(value, getattr(expected, name))
            mappings.append(value._mmap)
    assert all(mapping.closed for mapping in mappings)
    assert list(workspace.iterdir()) == [sentinel]
    assert path.exists()


@pytest.mark.parametrize("elements", [1, 13, 262144])
def test_chunked_training_moments_match_population_statistics(tmp_path, monkeypatch, elements):
    monkeypatch.setattr(cnn_data, "_CHUNK_ELEMENTS", elements)
    arrays = _arrays()
    arrays["train_grids"][:, 0] = 300
    arrays["train_grids"][:, 1] *= 1e-8
    arrays["train_targets"][:, 0] = 20
    arrays["validation_grids"] += 10000
    arrays["test_targets"] -= 10000
    path = _save(tmp_path, arrays)
    with open_cnn_dataset(path, workspace=tmp_path / "scratch") as data:
        actual = data.training_statistics()
    reference = []
    for name, axes in (("train_grids", (0, 2, 3)), ("train_targets", 0)):
        values = arrays[name].astype(np.float64)
        std = values.std(axis=axes)
        reference.extend([values.mean(axis=axes), np.where(std < 1e-6, 1.0, std)])
    for value, expected in zip(actual, reference):
        assert value.dtype == np.float32
        np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("name,replacement", [
    ("train_grids", np.zeros((1, 3, 7, 5))),
    ("validation_grids", np.zeros((5, 3, 6, 5))),
    ("test_targets", np.zeros((5, 2))),
    ("train_targets", np.zeros((19, 0))),
    ("train_grids", np.ones((19, 3, 7, 5), dtype=object)),
    ("train_grids", np.ones((19, 3, 7, 5), dtype=bool)),
    ("train_targets", np.full((19, 2), np.inf)),
    ("train_targets", np.full((19, 2), 1e100)),
])
def test_invalid_content_has_identical_memory_and_mapped_errors(tmp_path, name, replacement):
    arrays = _arrays()
    arrays[name] = replacement
    path = _save(tmp_path, arrays)
    with pytest.raises(CnnDatasetError) as expected:
        load_cnn_dataset(path)
    scratch = tmp_path / "scratch"
    with pytest.raises(CnnDatasetError) as actual:
        with open_cnn_dataset(path, workspace=scratch):
            pytest.fail("invalid data must not be yielded")
    assert (actual.value.code, actual.value.field) == (expected.value.code, expected.value.field)
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("problem", ["extra", "duplicate", "truncated", "tail", "allocation", "npy3"])
def test_mapped_reader_rejects_unsafe_archives_before_numpy_mapping(tmp_path, monkeypatch, problem):
    members = {}
    for name, values in _arrays().items():
        stream = io.BytesIO()
        np.lib.format.write_array(stream, values, version=(3, 0) if problem == "npy3" else (1, 0))
        members[name + ".npy"] = stream.getvalue()
    if problem == "extra":
        members["../escaped.npy"] = b"bad"
    elif problem == "truncated":
        members["train_grids.npy"] = members["train_grids.npy"][:-1]
    elif problem == "tail":
        members["train_grids.npy"] += b"bad"
    elif problem == "allocation":
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(stream, {
            "descr": "<f4", "fortran_order": False, "shape": (2**30, 3, 7, 5),
        })
        members["train_grids.npy"] = stream.getvalue()
    path = tmp_path / "malformed.npz"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
        if problem == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr("train_grids.npy", members["train_grids.npy"])
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("map opened before validation"))
    scratch = tmp_path / "scratch"
    with pytest.raises(CnnDatasetError):
        with open_cnn_dataset(path, workspace=scratch):
            pytest.fail("invalid archive")
    assert not list(scratch.iterdir())
    assert not (tmp_path / "escaped.npy").exists()


@pytest.mark.parametrize("when", ["read", "validation", "conversion", "statistics", "consumer"])
def test_cancellation_closes_all_scratch_files(tmp_path, monkeypatch, when):
    path = _save(tmp_path, _arrays(np.float64, fortran=True))
    scratch = tmp_path / "scratch"

    def cancel():
        raise CancellationRequested("stop")

    # Run cancellation after raw mappings exist, including converted mappings.
    original_chunks = cnn_data._chunks
    calls = 0

    def chunks(values, check=None):
        nonlocal calls
        calls += 1
        if when == "validation" or (when == "conversion" and calls == 7):
            cancel()
        yield from original_chunks(values, check)

    monkeypatch.setattr(cnn_data, "_chunks", chunks)
    with pytest.raises(CancellationRequested):
        with open_cnn_dataset(
            path, workspace=scratch, cancellation_check=cancel if when == "read" else None,
        ) as data:
            if when == "statistics":
                data.training_statistics(cancellation_check=cancel)
            cancel()
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("phase", ["extract", "convert"])
def test_disk_space_failure_is_structured_and_cleans_up(tmp_path, monkeypatch, phase):
    path = _save(tmp_path, _arrays(np.float64))
    usage = namedtuple("usage", "total used free")
    calls = 0

    def disk_usage(_):
        nonlocal calls
        calls += 1
        return usage(10**9, 0, 10**9 if phase == "convert" and calls == 1 else 0)

    monkeypatch.setattr(cnn_data.shutil, "disk_usage", disk_usage)
    scratch = tmp_path / "scratch"
    with pytest.raises(CnnDatasetError, match="insufficient temporary disk space"):
        with open_cnn_dataset(path, workspace=scratch):
            pytest.fail("disk budget must be checked")
    assert not list(scratch.iterdir())


def test_mapped_reader_never_eager_loads_an_archive(tmp_path, monkeypatch):
    path = _save(tmp_path, _arrays())
    original = np.load
    calls = []

    def checked_load(path, **kwargs):
        assert str(path).endswith(".npy")
        assert kwargs == {"mmap_mode": "r", "allow_pickle": False}
        calls.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(np, "load", checked_load)
    with open_cnn_dataset(path, workspace=tmp_path / "scratch"):
        pass
    assert len(calls) == 6


def test_validation_buffers_are_bounded_even_for_one_large_grid(tmp_path, monkeypatch):
    arrays = _arrays(np.float64, fortran=True)
    path = _save(tmp_path, arrays)
    monkeypatch.setattr(cnn_data, "_CHUNK_ELEMENTS", 13)
    original = np.isfinite
    sizes = []

    def finite(values):
        sizes.append(values.size)
        assert values.size <= 13
        return original(values)

    monkeypatch.setattr(np, "isfinite", finite)
    with open_cnn_dataset(path, workspace=tmp_path / "scratch") as data:
        data.training_statistics()
    assert sizes and max(sizes) == 13
