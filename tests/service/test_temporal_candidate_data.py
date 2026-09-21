from dataclasses import replace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
from tests.training.test_temporal_field_training import dataset


def source(tmp_path):
    dataset(tmp_path)
    parameters = {"point_ids": ["a", "b", "c"], "field_variables": ["pressure"], "sequence_length": 3}
    ref = ArtifactRef.from_local_file("temporal-v1", tmp_path / "temporal.npz", kind="dataset", format="npz", metadata={
        "contract_id": "same-grid-temporal-v1", "dataset_version": "v1",
        "point_ids": parameters["point_ids"], "field_variables": parameters["field_variables"]})
    return ref, parameters


def test_readonly_canonical_trajectory_and_no_expanded_windows(tmp_path):
    ref, parameters = source(tmp_path)
    before = ref.local_path().read_bytes()
    with open_temporal_candidate_data(ref.to_dict(), parameters) as (actual, data, identity):
        assert actual == ref and data.snapshots.shape == (40, 3, 1)
        assert len(data.plans["train"]) == 25
        assert not data.snapshots.flags.writeable and not data.times.flags.writeable
        assert identity["kind"] == "same-grid-observed-windows-v1"
    assert ref.local_path().read_bytes() == before


@pytest.mark.parametrize("problem", ["version", "axes", "contract", "kind", "format", "checksum", "size", "parameters"])
def test_invalid_source_rejected_before_loader(tmp_path, monkeypatch, problem):
    import dsnnml.service.temporal_candidate_data as module

    ref, parameters = source(tmp_path)
    if problem == "version":
        ref = replace(ref, metadata={**ref.metadata, "dataset_version": ""})
    elif problem == "axes":
        ref = replace(ref, metadata={**ref.metadata, "point_ids": ["b", "a", "c"]})
    elif problem == "contract":
        ref = replace(ref, metadata={**ref.metadata, "contract_id": "timeseries-supervised-v1"})
    elif problem == "kind":
        ref = replace(ref, kind="model")
    elif problem == "format":
        ref = replace(ref, format="parquet")
    elif problem == "checksum":
        ref = replace(ref, checksum="sha256:" + "0" * 64)
    elif problem == "size":
        monkeypatch.setattr(module, "MAX_TEMPORAL_BYTES", 1)
    else:
        parameters["legacy"] = 1
    monkeypatch.setattr(module, "load_temporal_field", lambda *a, **kw: pytest.fail("invalid source loaded"))
    with pytest.raises(ValueError):
        with open_temporal_candidate_data(ref.to_dict(), parameters):
            pytest.fail("invalid source yielded")


def test_changed_source_during_use_fails(tmp_path):
    ref, parameters = source(tmp_path)
    path = ref.local_path()
    with pytest.raises(ValueError, match="during use"):
        with open_temporal_candidate_data(ref.to_dict(), parameters):
            path.write_bytes(path.read_bytes() + b"changed")


def test_cancellation_stops_before_read(tmp_path):
    ref, parameters = source(tmp_path)

    def cancel(point):
        raise RuntimeError("cancel read")

    with pytest.raises(RuntimeError, match="cancel read"):
        with open_temporal_candidate_data(ref.to_dict(), parameters, check=cancel):
            pytest.fail("yielded after cancellation")
