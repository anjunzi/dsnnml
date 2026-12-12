"""Explicit candidate-only VAR-03 Conv1d/Conv3d publication acceptance."""

import copy

import onnx  # noqa: F401 -- qualified native import order

from tests.service.cnn_saved_lstm_output_acceptance import saved_outputs
from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as _verify_http,
)
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_nd_api import request_body as request_body
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source


def test_nd_v6_original_saved_definition_and_publication_only_retry(trained_source, request_body, tmp_path):
    body = copy.deepcopy(request_body)
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(
        custom_request()["graph"]["nodes"][1]["parameters"], epochs=1)
    _verify_http(trained_source, tmp_path, request_body=body, output_factory=saved_outputs,
                 version="v6", metadata_version="v3", scope="cnn_saved_lstm")
