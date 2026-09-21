import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.field_candidate_data import open_field_candidate_data
from tests.training.test_field_candidate_identity import data, fingerprint


def source(root):
    path = root / "fields.npz"
    np.savez(path, **data())
    ref = ArtifactRef.from_local_file("fields", path, kind="dataset", format="npz", metadata={
        "contract_id": "temporal-field-surrogate-v1", "dataset_version": "v1",
        "condition_variables": ["a", "b"], "field_variables": ["pressure"]})
    return path, ref.to_dict()


def open_data(ref, **kwargs):
    return open_field_candidate_data(ref, sequence_length=3, stride=5,
                                     condition_variables=["a", "b"], field_variables=["pressure"], **kwargs)


def test_pinned_read_matches_internal_identity(tmp_path):
    path, ref = source(tmp_path)
    before = path.read_bytes()
    with open_data(ref) as (actual, arrays, identity):
        assert actual.to_dict() == ref
        assert identity == fingerprint(data())
        assert all(not value.flags.writeable for value in arrays.values())
    assert before == path.read_bytes()


@pytest.mark.parametrize("field,value", [("kind", "stage_output"), ("format", "parquet"),
    ("checksum", None), ("checksum", "0" * 64), ("checksum", "sha256:" + "0" * 64)])
def test_invalid_reference_rejected(tmp_path, field, value):
    _, ref = source(tmp_path)
    ref[field] = value
    with pytest.raises(ValueError):
        with open_data(ref):
            pytest.fail("accepted invalid reference")


@pytest.mark.parametrize("field,value", [("contract_id", "same-grid-temporal-v1"), ("dataset_version", ""),
    ("dataset_version", " v1"), ("dataset_version", None), ("condition_variables", ["b", "a"]),
    ("field_variables", ["temperature"])])
def test_invalid_owner_metadata_rejected(tmp_path, field, value):
    _, ref = source(tmp_path)
    ref["metadata"][field] = value
    with pytest.raises(ValueError, match="ordered variable metadata"):
        with open_data(ref):
            pytest.fail("accepted invalid metadata")


def test_changes_during_use_rejected(tmp_path):
    path, ref = source(tmp_path)
    with pytest.raises(ValueError, match="during use"):
        with open_data(ref):
            changed = data()
            changed["conditions"][0, 0] += 1
            np.savez(path, **changed)


def test_changes_during_loading_rejected(tmp_path, monkeypatch):
    import dsnnml.service.field_candidate_data as module

    path, ref = source(tmp_path)
    original = module.load_field_candidate_data

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        changed = data()
        changed["conditions"][0, 0] += 1
        np.savez(path, **changed)
        return result

    monkeypatch.setattr(module, "load_field_candidate_data", mutate)
    with pytest.raises(ValueError, match="during loading"):
        with open_data(ref):
            pytest.fail("accepted changed file")


def test_cancellation_and_no_reference_coercion(tmp_path):
    _, ref = source(tmp_path)

    def cancel(point):
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        with open_data(ref, check=cancel):
            pytest.fail("ignored cancellation")
    with pytest.raises(ValueError, match="ArtifactRef object"):
        with open_data("fields.npz"):
            pytest.fail("accepted plain filename")
