"""Hash and HDF5 parsing must consume the same private source snapshot."""
import hashlib

import pytest

from scripts import prepare_pdebench_cnn as bench


@pytest.mark.parametrize("change", [False, True])
def test_local_parse_uses_bytes_matching_reported_source(tmp_path, monkeypatch, change):
    source = tmp_path / "source.hdf5"
    original, replacement = b"approved source!", b"modified source!"
    source.write_bytes(original)
    monkeypatch.setattr(bench, "OFFICIAL_MD5", hashlib.md5(original).hexdigest())
    observed = []

    def extract(stream):
        if change:
            # Keep the same file/inode: an open handle alone is not a snapshot.
            with source.open("r+b") as writer:
                writer.write(replacement)
        payload = stream.read()
        observed.append(stream)
        return payload, payload

    monkeypatch.setattr(bench, "extract_hdf5", extract)
    x, y, provenance = bench.official_arrays(source)
    assert x == y == original
    assert provenance["sha256"] == hashlib.sha256(x).hexdigest()
    assert provenance["md5"] == hashlib.md5(x).hexdigest()
    assert observed[0].closed
    assert source.read_bytes() == (replacement if change else original)


def test_failed_parse_closes_snapshot_without_changing_source(tmp_path, monkeypatch):
    source = tmp_path / "source.hdf5"
    payload = b"synthetic invalid HDF5"
    source.write_bytes(payload)
    monkeypatch.setattr(bench, "OFFICIAL_MD5", hashlib.md5(payload).hexdigest())
    observed = []

    def extract(stream):
        observed.append(stream)
        raise ValueError("synthetic parser failure")

    monkeypatch.setattr(bench, "extract_hdf5", extract)
    with pytest.raises(ValueError, match="parser failure"):
        bench.official_arrays(source)
    assert observed[0].closed
    assert source.read_bytes() == payload


def test_wrong_source_digest_never_reaches_parser(tmp_path, monkeypatch):
    source = tmp_path / "source.hdf5"
    source.write_bytes(b"unapproved bytes")
    monkeypatch.setattr(bench, "extract_hdf5", lambda *_: pytest.fail("unapproved source parsed"))
    with pytest.raises(ValueError, match="MD5 mismatch"):
        bench.official_arrays(source)


def test_local_snapshot_budget_refuses_before_parser_and_closes_temp(tmp_path, monkeypatch):
    source = tmp_path / "source.hdf5"
    source.write_bytes(b"12345")
    monkeypatch.setattr(bench, "MAX_LOCAL_SOURCE_BYTES", 4)
    monkeypatch.setattr(bench, "extract_hdf5", lambda *_: pytest.fail("oversized source parsed"))
    factory = bench.tempfile.TemporaryFile
    opened = []

    def create(**kwargs):
        stream = factory(dir=tmp_path, **kwargs)
        opened.append(stream)
        return stream

    monkeypatch.setattr(bench.tempfile, "TemporaryFile", create)
    with pytest.raises(ValueError, match="snapshot budget"):
        bench.official_arrays(source)
    assert opened[0].closed
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == b"12345"


def test_real_hdf5_parse_retains_verified_arrays_after_source_mutation(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    source = tmp_path / "source.hdf5"
    shape = (bench.GRID, bench.GRID)
    with h5py.File(str(source), "w") as data:
        data.create_dataset("nu", (10000,) + shape, dtype="f4", chunks=(1,) + shape, fillvalue=2)
        data.create_dataset("tensor", (10000, 1) + shape, dtype="f4", chunks=(1, 1) + shape, fillvalue=3)
    original = source.read_bytes()
    monkeypatch.setattr(bench, "OFFICIAL_MD5", hashlib.md5(original).hexdigest())
    extract = bench.extract_hdf5

    def change_before_parse(stream):
        with h5py.File(str(source), "r+") as data:
            data["nu"][0, 0, 0] = 99
        return extract(stream)

    monkeypatch.setattr(bench, "extract_hdf5", change_before_parse)
    x, y, provenance = bench.official_arrays(source)
    assert x.shape == y.shape == (96, 128, 128)
    assert (x == 2).all() and (y == 3).all()
    assert provenance["sha256"] == hashlib.sha256(original).hexdigest()
    assert source.read_bytes() != original
