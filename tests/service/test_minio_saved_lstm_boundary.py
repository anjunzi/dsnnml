"""Real HTTP acceptance refuses cross-version selections before effects."""

import hashlib
import importlib
import json
import sys

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from tests.service.test_s3_cnn_saved_lstm_publication_contract import saved_configuration

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only real acceptance entries")


@pytest.mark.parametrize("entry", ["minio_cnn_publication_acceptance", "minio_preparation_acceptance",
                                  "minio_service_exit_acceptance"])
@pytest.mark.parametrize("mismatch", ["v6_missing_flag", "v5_saved_flag", "v4_saved_flag", "unknown_variant",
                                     "non_cnn", "non_boolean"])
def test_real_entry_refuses_saved_scope_confusion_before_effects(tmp_path, entry, mismatch):
    raw = saved_configuration()
    variant, saved = None, True
    if mismatch == "v6_missing_flag":
        saved = False
    elif mismatch == "v5_saved_flag":
        raw.update(schema_version="s3-publication-service-v5", variant_scope="custom_cnn_preset_lstm")
        variant = "custom2d"
    elif mismatch == "v4_saved_flag":
        raw["schema_version"] = "s3-publication-service-v4"
        raw.pop("variant_scope")
    elif mismatch == "unknown_variant":
        variant = "saved_lstm"
    elif mismatch == "non_boolean":
        saved = "true"
    else:
        raw.pop("variant_scope")
        raw.update(schema_version="s3-publication-service-v3", execution_shape="same_grid_temporal_v1")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    verify = importlib.import_module("tests.service." + entry).verify_http
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="CNN acceptance selection differs"):
        verify(output=output, config=config, config_path=path, common={}, writer={}, replacement={},
               tag=None, owner=None, cnn_variant=variant, cnn_saved_lstm=saved)
    assert not output.exists()
