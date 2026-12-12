"""Explicit candidate-only VAR-02 ND HTTP acceptance; not ordinary collection."""

import copy

import onnx  # noqa: F401 -- qualified native import order

from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as _verify_http,
)
from tests.service.test_cnn_temporal_nd_api import request_body as request_body
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source


def test_nd_v5_original_receipt_and_publication_only_retry(trained_source, request_body, tmp_path):
    request = copy.deepcopy(request_body)
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    _verify_http(trained_source, tmp_path, request_body=request)
