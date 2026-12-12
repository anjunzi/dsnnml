import hashlib
import io
import json

import numpy as np
import pytest

from scripts import prepare_pdebench_cnn as bench


def test_independent_slice_is_bounded_and_uses_same_conversion():
    from scripts.verify_darcy_followup import START, STOP

    assert 96 <= START < STOP and STOP - START == 64
    for start, stop in ((-1, 1), (0, 97), (10000, 10001), (1, 1)):
        with pytest.raises(ValueError, match="bounded"):
            bench.extract_hdf5(None, start=start, stop=stop)
    x, y, _ = bench.synthetic_arrays()
    grids, labels = bench.grid_and_mean(x[:2], y[:2], 2)
    original, _ = bench.adapt(x, y)
    np.testing.assert_array_equal(grids, original["train_grids"][:2])
    np.testing.assert_array_equal(labels, original["train_targets"][:2])


def test_disjoint_windows_and_full_resolution_mean(tmp_path):
    x, y, _ = bench.synthetic_arrays()
    arrays, ranges = bench.adapt(x, y)
    assert ranges == {"train": [0, 64], "validation": [64, 80], "test": [80, 96]}
    assert arrays["train_grids"].shape == (64, 1, 32, 32)
    assert arrays["test_targets"][0, 0] == pytest.approx(y[80].mean(dtype=np.float64))
    assert arrays["test_grids"][0, 0, 3, 6] == pytest.approx(x[80, 12:16, 24:28].mean(dtype=np.float64))
    request = bench.prepare(tmp_path / "new")
    manifest = json.loads((request.parent / "benchmark_manifest.json").read_bytes())
    assert manifest["source"]["kind"] == "synthetic_fixture" and not manifest["full_field_prediction"]
    assert manifest["dataset_sha256"] == hashlib.sha256((request.parent / "darcy_mean_grids.npz").read_bytes()).hexdigest()


@pytest.mark.parametrize("fault", ["nan", "shape", "nonpositive"])
def test_invalid_data_fail_before_windowing(fault):
    x, y, _ = bench.synthetic_arrays()
    if fault == "nan":
        y[-1, 0, 0] = np.nan
    elif fault == "shape":
        x = x[:-1]
    else:
        x[0, 0, 0] = 0
    with pytest.raises(ValueError, match="invalid Darcy|must be positive"):
        bench.adapt(x, y)


def test_hdf5_layout_slicing_and_hash_rejection(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "layout-fixture.hdf5"
    shape = (bench.GRID, bench.GRID)
    with h5py.File(str(path), "w") as source:
        source.create_dataset("nu", (10000,) + shape, dtype="f4", chunks=(1,) + shape, fillvalue=2)
        source.create_dataset("tensor", (10000, 1) + shape, dtype="f4", chunks=(1, 1) + shape, fillvalue=3)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        bench.official_arrays(path)
    # Exercise extraction with an explicitly pinned synthetic fixture, not the release checksum.
    monkeypatch.setattr(bench, "OFFICIAL_MD5", hashlib.md5(path.read_bytes()).hexdigest())
    x, y, _ = bench.official_arrays(path)
    assert x.shape == y.shape == (96, 128, 128)
    assert np.all(x == 2) and np.all(y == 3)


@pytest.mark.parametrize("fault", [None, "full_response", "changed_etag", "budget"])
def test_http_range_does_not_accept_full_response_or_changed_object(fault, monkeypatch):
    monkeypatch.setattr(bench, "BLOCK_BYTES", 4)
    monkeypatch.setattr(bench, "REMOTE_BUDGET", 4 if fault == "budget" else 8)
    fetched = []

    class Response(io.BytesIO):
        def geturl(self):
            return bench.OFFICIAL_URL

    def mock(request, timeout):
        begin, end = map(int, request.get_header("Range")[6:].split("-"))
        fetched.append(begin)
        response = Response(b"abcdefgh"[begin:end + 1])
        response.status = 200 if fault == "full_response" else 206
        response.headers = {"Content-Range": f"bytes {begin}-{end}/8",
                            "ETag": '"changed"' if begin and fault == "changed_etag" else '"fixed"'}
        if begin:
            assert request.get_header("If-match") == '"fixed"'
        return response

    monkeypatch.setattr(bench, "urlopen", mock)
    if fault is None:
        with bench.OfficialRangeReader() as reader:
            reader.seek(2)
            assert reader.read(5) == b"cdefg"
            reader.seek(0)
            assert reader.read(2) == b"ab"
            assert reader.downloaded == 8
        assert fetched == [0, 4]
    else:
        with pytest.raises(ValueError, match="pinned|identity|budget"):
            with bench.OfficialRangeReader() as reader:
                reader.read(8)
