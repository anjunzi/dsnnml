from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.schemas import ProductionOrderSubmit
from scripts.generate_minimal_field_surrogate_dataset import (
    generate as generate_field_surrogate,
)
from scripts.generate_minimal_rbf_dataset import generate as generate_rbf
from scripts.generate_minimal_reduction_rom_datasets import (
    generate as generate_reduction_rom,
)


def _sha256(path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_order_contract(request):
    """Check wire/graph shape only; this does not submit or train an order."""
    order = ProductionOrderSubmit.model_validate(request)
    graph = ModelGraph.from_dict(order.recipe_snapshot)
    ports = {
        node.node_id + "." + port
        for node in graph.nodes
        for port in node.input_ports
    }
    assert order.data_bindings
    assert set(order.data_bindings) <= ports
    assert order.device == "cpu"


def test_fixed_field_surrogate_generator_writes_complete_reproducible_contract(tmp_path):
    paths = generate_field_surrogate(tmp_path, samples=14, seed=41)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    request = json.loads(paths["request"].read_text(encoding="utf-8"))
    _validate_order_contract(request)

    with np.load(paths["dataset"], allow_pickle=False) as payload:
        assert set(payload.files) == {
            "conditions",
            "coarse_fields",
            "dense_fields",
            "coarse_coords",
            "dense_coords",
        }
        assert payload["conditions"].shape == (14, 3)
        assert payload["coarse_fields"].shape == (14, 4)
        assert payload["dense_fields"].shape == (14, 9)
    assert manifest["checksum"] == _sha256(paths["dataset"])
    assert manifest["contract_id"] == "temporal-field-surrogate-v1"
    assert request["data_bindings"]["surrogate.training_data"]["metadata"]["contract_id"] == manifest["contract_id"]
    assert request["idempotency_key"].startswith("minimal-field-surrogate-contract-v1-")
    assert request["recipe_snapshot"]["nodes"][0]["component"] == "FieldSurrogate"
    assert request["data_bindings"]["surrogate.training_data"]["checksum"] == (
        manifest["checksum"]
    )


def test_reduction_rom_generator_shares_two_inputs_across_four_valid_orders(tmp_path):
    paths = generate_reduction_rom(tmp_path, snapshot_rows=12, states=8, seed=47)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    snapshots = pd.read_parquet(paths["snapshots"])
    with np.load(paths["lti_system"], allow_pickle=False) as payload:
        assert payload["A"].shape == (8, 8)
        assert payload["B"].shape == (8, 1)
        assert payload["C"].shape == (1, 8)
        assert payload["D"].shape == (1, 1)
        assert np.max(np.linalg.eigvals(payload["A"]).real) < 0.0
        assert np.allclose(payload["D"], 0.0)
    assert snapshots.shape == (12, 4)
    assert manifest["files"]["snapshots_minimal.parquet"]["contract_id"] == (
        "field-snapshots-v1"
    )
    assert manifest["files"]["lti_system_minimal.npz"]["contract_id"] == (
        "continuous-lti-v1"
    )
    assert set(manifest["orders"]) == {
        "pod",
        "dmd",
        "krylov",
        "balanced_truncation",
    }
    components = set()
    checksums = set()
    for key in manifest["orders"]:
        request = json.loads(paths["request_" + key].read_text(encoding="utf-8"))
        _validate_order_contract(request)
        components.add(request["recipe_snapshot"]["nodes"][0]["component"])
        if key in {"pod", "dmd"}:
            assert request["data_bindings"]["reducer.snapshots"]["metadata"]["contract_id"] == "field-snapshots-v1"
            assert request["idempotency_key"].startswith(f"minimal-{key}-contract-v1-")
        else:
            assert request["data_bindings"]["reducer.lti_system"]["metadata"]["contract_id"] == "continuous-lti-v1"
            assert request["idempotency_key"].startswith(f"minimal-{key}-contract-v1-")
        checksums.update(
            binding["checksum"] for binding in request["data_bindings"].values()
        )
    assert components == {
        "PODReducer",
        "DMDReducer",
        "KrylovReducer",
        "BalancedTruncationReducer",
    }
    assert checksums == {_sha256(paths["snapshots"]), _sha256(paths["lti_system"])}


def test_generators_reject_sizes_below_the_execution_contract(tmp_path):
    with pytest.raises(ValueError, match="at least 14"):
        generate_field_surrogate(tmp_path / "field", samples=13, seed=41)
    with pytest.raises(ValueError, match="at least 6"):
        generate_reduction_rom(
            tmp_path / "reduction", snapshot_rows=5, states=8, seed=47
        )
    with pytest.raises(ValueError, match="at least 5"):
        generate_reduction_rom(
            tmp_path / "rom", snapshot_rows=12, states=4, seed=47
        )
    with pytest.raises(ValueError, match="at least 2"):
        generate_rbf(tmp_path / "rbf", fit_samples=1)


def test_rbf_generator_writes_complete_reproducible_contract(tmp_path):
    paths = generate_rbf(tmp_path, fit_samples=6)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    request = json.loads(paths["request"].read_text(encoding="utf-8"))
    _validate_order_contract(request)

    with np.load(paths["dataset"], allow_pickle=False) as payload:
        assert set(payload.files) == {
            "source_coords",
            "target_coords",
            "fit_samples",
            "validation_source_values",
            "validation_target_values",
        }
        assert payload["source_coords"].shape == (9, 2)
        assert payload["target_coords"].shape == (25, 2)
        assert payload["fit_samples"].shape == (6, 9)
    assert manifest["checksum"] == _sha256(paths["dataset"])
    assert manifest["contract_id"] == "rbf-interpolation-v1"
    assert request["recipe_snapshot"]["nodes"][0]["component"] == "RBFLifter"
    assert request["data_bindings"]["lifter.interpolation_data"]["checksum"] == (
        manifest["checksum"]
    )


@pytest.mark.parametrize("generator,kwargs", [
    (generate_field_surrogate, {"samples": 14.0, "seed": 41}),
    (generate_field_surrogate, {"samples": 14, "seed": -1}),
    (generate_field_surrogate, {"samples": 14, "seed": True}),
    (generate_rbf, {"fit_samples": 6.0}),
    (generate_rbf, {"fit_samples": "6"}),
    (generate_reduction_rom, {"snapshot_rows": 12, "states": 4, "seed": 47}),
    (generate_reduction_rom, {"snapshot_rows": 12, "states": 8.0, "seed": 47}),
    (generate_reduction_rom, {"snapshot_rows": 12.0, "states": 8, "seed": 47}),
    (generate_reduction_rom, {"snapshot_rows": 12, "states": 8, "seed": -1}),
    (generate_reduction_rom, {"snapshot_rows": 12, "states": 8, "seed": True}),
])
def test_invalid_parameters_do_not_create_or_overwrite_files(tmp_path, generator, kwargs):
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        generator(target, **kwargs)
    assert not target.exists()
    target.mkdir()
    names = ["snapshots_minimal.parquet", "lti_system_minimal.npz",
             "field_surrogate_training_minimal.npz", "rbf_reconstruction_minimal.npz"]
    for name in names:
        (target / name).write_bytes(b"existing user data")
    with pytest.raises(ValueError):
        generator(target, **kwargs)
    assert {path.name: path.read_bytes() for path in target.iterdir()} == {
        name: b"existing user data" for name in names
    }
