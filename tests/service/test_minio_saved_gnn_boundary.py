"""Saved GNN live acceptance entries reject wrong scopes before side effects."""

import hashlib
import importlib
import json
import sys

import onnx  # noqa: F401 -- native import order
import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from tests.service.test_s3_saved_gnn_publication_contract import saved_gnn_configuration

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only real acceptance entries")


@pytest.mark.parametrize("entry", ["minio_field_publication_acceptance", "minio_preparation_acceptance", "minio_service_exit_acceptance"])
@pytest.mark.parametrize("mismatch", ["missing_flag", "old_v2", "missing_variant", "unknown_variant", "non_gnn", "non_boolean"])
def test_real_entry_rejects_saved_gnn_confusion_before_effects(tmp_path, entry, mismatch):
    raw = saved_gnn_configuration()
    variant, saved = "sage-no-pinn", True
    if mismatch == "missing_flag":
        saved = False
    elif mismatch == "old_v2":
        raw.update(schema_version="s3-publication-service-v2")
        raw.pop("variant_scope")
    elif mismatch == "missing_variant":
        variant = None
    elif mismatch == "unknown_variant":
        variant = "derived_pod"
    elif mismatch == "non_boolean":
        saved = "true"
    else:
        raw.update(schema_version="s3-publication-service-v2", component="FieldSurrogate")
        raw.pop("variant_scope")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="GNN acceptance selection differs"):
        importlib.import_module("tests.service." + entry).verify_http(
            output=output, config=config, config_path=path, common={}, writer={}, replacement={},
            tag=None, owner=None, graph_variant=variant, graph_saved_gnn=saved)
    assert not output.exists()
