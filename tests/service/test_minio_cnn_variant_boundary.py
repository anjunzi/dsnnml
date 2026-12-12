"""Explicit live acceptance entries must reject scope confusion before effects."""

import hashlib
import importlib
import json
import sys

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from tests.service.test_s3_cnn_variant_publication_contract import variant_configuration

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only real acceptance entries")


@pytest.mark.parametrize("entry", ["minio_cnn_publication_acceptance", "minio_preparation_acceptance",
                                  "minio_service_exit_acceptance"])
@pytest.mark.parametrize("mismatch", ["v5_missing_variant", "v5_unknown_variant", "v4_named_variant", "non_cnn"])
def test_real_entry_refuses_scope_mismatch_before_output_or_network(tmp_path, entry, mismatch):
    raw = variant_configuration()
    variant = "custom2d"
    if mismatch == "v5_missing_variant":
        variant = None
    elif mismatch == "v5_unknown_variant":
        variant = "saved_lstm"
    else:
        raw.pop("variant_scope")
        raw["schema_version"] = "s3-publication-service-v4"
        if mismatch == "non_cnn":
            raw["schema_version"] = "s3-publication-service-v3"
            raw["execution_shape"] = "same_grid_temporal_v1"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    verify = importlib.import_module("tests.service." + entry).verify_http
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="CNN acceptance selection differs"):
        verify(output=output, config=config, config_path=path, common={}, writer={}, replacement={},
               tag=None, owner=None, cnn_variant=variant)
    assert not output.exists()
