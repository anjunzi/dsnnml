"""Live v8 entries reject mismatched scopes before task or storage effects."""

import hashlib
import importlib
import json
import sys

import onnx  # noqa: F401 -- native import order
import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from tests.service.test_s3_derived_pod_publication_contract import derived_pod_configuration

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only acceptance entries")


@pytest.mark.parametrize("entry", ["minio_field_publication_acceptance", "minio_preparation_acceptance", "minio_service_exit_acceptance"])
@pytest.mark.parametrize("mismatch", ["missing_flag", "old_v2", "old_v7", "missing_variant", "unknown_variant", "non_gnn", "non_boolean", "both_flags"])
def test_real_entry_rejects_derived_pod_confusion_before_effects(tmp_path, entry, mismatch):
    raw = derived_pod_configuration()
    variant, derived, saved = "sage-no-pinn", True, False
    if mismatch == "missing_flag":
        derived = False
    elif mismatch in {"old_v2", "non_gnn"}:
        raw.update(schema_version="s3-publication-service-v2",
                   component="FieldSurrogate" if mismatch == "non_gnn" else "GNNTopologyModel")
        raw.pop("variant_scope")
    elif mismatch == "old_v7":
        raw.update(schema_version="s3-publication-service-v7", variant_scope="graph_saved_gnn")
    elif mismatch == "missing_variant":
        variant = None
    elif mismatch == "unknown_variant":
        variant = "derived_pod"
    elif mismatch == "both_flags":
        saved = True
    else:
        derived = "true"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="GNN acceptance selection differs"):
        importlib.import_module("tests.service." + entry).verify_http(
            output=output, config=config, config_path=path, common={}, writer={}, replacement={},
            tag=None, owner=None, graph_variant=variant, graph_saved_gnn=saved, graph_derived_pod=derived)
    assert not output.exists()


@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars", "sage-automatic"])
def test_shared_recipe_matches_v8_configuration_and_requested_rank(tmp_path, variant):
    from tests.service.minio_field_publication_acceptance import (
        validate_graph_variant,
        variant_request,
    )

    raw = derived_pod_configuration()
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    validate_graph_variant(config, variant, derived_pod=True)
    body, data, aggregator, n_vars = variant_request(tmp_path, variant, derived_pod=True)
    nodes = {n["component"]: n for n in body["recipe_snapshot"]["nodes"]}
    pod = nodes["PODReducer"]["parameters"]
    assert set(pod) == {"component_definition"}
    assert pod["component_definition"]["configuration"]["n_modes"] == (None if variant == "sage-automatic" else 2)
    assert "component_definition" in nodes["GNNTopologyModel"]["parameters"]
    assert nodes["PODDecoder"].get("parameters", {}) == {}
    assert (aggregator, n_vars) == ("sage" if variant.startswith("sage-") else "gat", 2 if variant == "sage-two-vars" else 1)
    checksum = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    assert all(ref["checksum"] == checksum for ref in body["data_bindings"].values())


@pytest.mark.parametrize("flags,variant", [({}, "sage-automatic"), ({"saved_gnn": True}, "sage-automatic"),
    ({"saved_gnn": True, "derived_pod": True}, "sage-no-pinn"), ({"derived_pod": 1}, "sage-no-pinn"),
    ({"derived_pod": True}, "unknown")])
def test_shared_recipe_refuses_ambiguous_scope_before_writing(tmp_path, flags, variant):
    from tests.service.minio_field_publication_acceptance import variant_request

    before = list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="unsupported explicit graph acceptance variant"):
        variant_request(tmp_path, variant, **flags)
    assert list(tmp_path.iterdir()) == before
