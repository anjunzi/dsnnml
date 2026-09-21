import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import gnn_candidate_data as reader
from dsnnml.service.gnn_incremental import load_gnn_parent
from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint
from tests.service.test_gnn_snapshot import arrays


def fixture(tmp_path, dtype=np.float32, fortran=False):
    conditions, fields, *_ = arrays()
    path = tmp_path / "field.npz"
    def cast(value):
        return np.array(value, dtype=dtype, order="F" if fortran else "C")
    np.savez_compressed(path, conditions=cast(conditions), fields=cast(fields))
    parameters = {"condition_variables": ["position", "angle"], "field_variables": ["pressure"],
                  "n_rings": 3, "n_sectors": 4, "n_vars": 1,
                  "train_ratio": .5, "val_ratio": .25, "test_ratio": .25, "split_seed": 42}
    ref = ArtifactRef.from_local_file("field", path, kind="dataset", format="npz", metadata={
        "contract_id": "annulus-field-pairs-v1", "dataset_version": "new-v1",
        "condition_variables": parameters["condition_variables"], "field_variables": parameters["field_variables"],
        "topology": {"n_rings": 3, "n_sectors": 4, "n_vars": 1},
    }).to_dict()
    return path, ref, parameters


def repin(path, ref):
    ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("dtype,fortran", [(np.float32, False), (np.float64, True), (np.int16, False), (">f4", True)])
def test_canonical_bounded_arrays_match_production_split_without_rng_or_writes(tmp_path, dtype, fortran):
    path, ref, parameters = fixture(tmp_path, dtype, fortran)
    before, rng = path.read_bytes(), torch.get_rng_state().clone()
    with reader.open_gnn_candidate_data(ref, parameters) as (actual, data, identity):
        with np.load(path) as original:
            np.testing.assert_array_equal(data.conditions, original["conditions"].astype(np.float32))
            np.testing.assert_array_equal(data.fields, original["fields"].astype(np.float32))
        order = torch.randperm(12, generator=torch.Generator().manual_seed(42)).numpy()
        assert identity == gnn_dataset_fingerprint(data.conditions, data.fields, order[:6], order[6:9], order[9:])
        assert actual.to_dict() == ref
        for values in (data.conditions, data.fields, data.train, data.validation, data.holdout):
            assert not values.flags.writeable
        assert data.conditions.flags.c_contiguous and data.fields.flags.c_contiguous
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("problem", ["version", "contract", "checksum", "variables", "topology", "n_vars", "topology_bool",
                                    "params_bool", "ratios", "seed", "seed_bool", "seed_overflow", "tiny_split",
                                    "file_budget", "expanded_budget", "canonical_budget", "rows", "nodes", "remote"])
def test_metadata_and_budget_rejection(tmp_path, monkeypatch, problem):
    path, ref, parameters = fixture(tmp_path)
    metadata = ref["metadata"]
    if problem == "version":
        metadata.pop("dataset_version")
    elif problem == "contract":
        metadata["contract_id"] = "grid-supervised-v1"
    elif problem == "checksum":
        ref["checksum"] = "sha256:" + "0" * 64
    elif problem == "variables":
        metadata["condition_variables"] = list(reversed(metadata["condition_variables"]))
    elif problem == "topology":
        metadata["topology"].update(n_rings=4, n_sectors=3)
    elif problem == "n_vars":
        metadata["topology"]["n_vars"] = 2
    elif problem == "topology_bool":
        metadata["topology"]["n_vars"] = True
    elif problem == "params_bool":
        parameters["n_vars"] = True
    elif problem == "ratios":
        parameters["train_ratio"] = float("nan")
    elif problem in {"seed", "seed_bool", "seed_overflow"}:
        parameters["split_seed"] = {"seed": -1, "seed_bool": True, "seed_overflow": 2**64}[problem]
    elif problem == "tiny_split":
        parameters.update(train_ratio=.05, val_ratio=.05, test_ratio=.9)
    elif problem == "file_budget":
        monkeypatch.setattr(reader, "MAX_DATA_BYTES", 10)
    elif problem == "expanded_budget":
        np.savez_compressed(path, conditions=np.zeros((100, 2)), fields=np.zeros((100, 12)))
        repin(path, ref)
        monkeypatch.setattr(reader, "MAX_DATA_BYTES", 1000)
    elif problem == "canonical_budget":
        np.savez_compressed(path, conditions=np.zeros((100, 2), dtype=np.int8), fields=np.zeros((100, 12), dtype=np.int8))
        repin(path, ref)
        monkeypatch.setattr(reader, "MAX_DATA_BYTES", 2000)
    elif problem == "rows":
        monkeypatch.setattr(reader, "MAX_ROWS", 5)
    elif problem == "nodes":
        monkeypatch.setattr(reader, "MAX_GRAPH_NODES", 8)
    else:
        ref["uri"] = "https://invalid.example/field.npz"
    if problem != "tiny_split":
        monkeypatch.setattr(np.lib.format, "read_array", lambda *a, **kw: pytest.fail("rejected declaration allocated"))
    with pytest.raises(ValueError):
        with reader.open_gnn_candidate_data(ref, parameters):
            pytest.fail("invalid data admitted")


@pytest.mark.parametrize("problem", ["extra", "duplicate", "missing", "path", "object", "complex", "bool", "string",
                                    "nan", "inf", "overflow", "rows", "width", "rank", "truncated", "npy_version"])
def test_invalid_archive_and_arrays(tmp_path, problem):
    path, ref, parameters = fixture(tmp_path)
    conditions, fields, *_ = arrays()
    if problem in {"extra", "missing", "path"}:
        values = {"conditions": conditions, "fields": fields}
        if problem == "extra":
            values["ignored"] = np.zeros(1)
        elif problem == "missing":
            values.pop("fields")
        else:
            values["../fields"] = values.pop("fields")
        np.savez_compressed(path, **values)
    elif problem == "duplicate":
        with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning):
            archive.writestr("fields.npy", b"duplicate")
    elif problem in {"truncated", "npy_version"}:
        header = io.BytesIO()
        np.lib.format.write_array(header, conditions, version=(3, 0) if problem == "npy_version" else (1, 0))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("conditions.npy", header.getvalue() if problem == "npy_version" else header.getvalue()[:-1])
            other = io.BytesIO()
            np.lib.format.write_array(other, fields)
            archive.writestr("fields.npy", other.getvalue())
    else:
        if problem in {"object", "complex", "bool", "string"}:
            fields = fields.astype({"object": object, "complex": complex, "bool": bool, "string": str}[problem])
        elif problem in {"nan", "inf", "overflow"}:
            fields = fields.astype(np.float64)
            fields[-1, 0] = {"nan": float("nan"), "inf": float("inf"), "overflow": 1e100}[problem]
        elif problem == "rows":
            fields = fields[:-1]
        elif problem == "width":
            fields = fields[:, :-1]
        else:
            fields = fields.reshape(12, 3, 4)
        np.savez_compressed(path, conditions=conditions, fields=fields)
    repin(path, ref)
    with pytest.raises(ValueError):
        with reader.open_gnn_candidate_data(ref, parameters):
            pytest.fail("invalid arrays admitted")


@pytest.mark.parametrize("when", ["gnn_candidate_data_header", "gnn_candidate_data_convert", "gnn_candidate_data_split",
                                 "gnn_candidate_data_fingerprint"])
def test_cancel_leaves_no_files_or_rng_changes(tmp_path, when):
    path, ref, parameters = fixture(tmp_path)
    before, rng = path.read_bytes(), torch.get_rng_state().clone()
    def check(point):
        if point == when:
            raise RuntimeError("cancel requested")
    with pytest.raises(RuntimeError, match="cancel requested"):
        with reader.open_gnn_candidate_data(ref, parameters, check=check):
            pytest.fail("canceled data admitted")
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("during_load", [False, True])
def test_file_change_rejected_before_or_after_use(tmp_path, during_load):
    path, ref, parameters = fixture(tmp_path)
    changed = []
    def change():
        path.write_bytes(path.read_bytes() + b"changed")
        changed.append(True)
    def check(point):
        if during_load and point == "gnn_candidate_data_fingerprint" and not changed:
            change()
    with pytest.raises(ValueError, match="changed during"):
        with reader.open_gnn_candidate_data(ref, parameters, check=check):
            assert not during_load
            change()


def test_actual_new_arrays_feed_parent_preparation(tmp_path):
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from tests.service.test_gnn_parent_snapshot import parent_fixture

    parent, native, manifest_path, manifest, spec = parent_fixture(tmp_path)
    path, ref, parameters = fixture(tmp_path)
    with reader.open_gnn_candidate_data(ref, parameters) as (_, _, old_identity):
        pass
    payload = torch.load(native, map_location="cpu", weights_only=True)
    payload["dataset_fingerprint"] = old_identity
    torch.save(payload, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    spec["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    model = GNNTopologyModel(GNNTopologyConfig(**payload["config"]))
    with reader.open_gnn_candidate_data(ref, parameters) as (_, _, identity):
        with pytest.raises(ValueError, match="changed training arrays"):
            load_gnn_parent(tmp_path / "child", spec, model, identity)
    conditions, fields, *_ = arrays()
    conditions += .5
    np.savez_compressed(path, conditions=conditions, fields=fields)
    repin(path, ref)
    with reader.open_gnn_candidate_data(ref, parameters) as (_, _, identity):
        original = copy.deepcopy(payload["pod"])
        pod, lineage = load_gnn_parent(tmp_path / "child", spec, model, identity)
        assert lineage["candidate_dataset_fingerprint"] == identity
        for key, tensor in original["state_dict"].items():
            assert torch.equal(tensor, pod["state_dict"][key])
