"""Actual shared live-input recipe on the retained D97 v7 candidate, no real S3."""

from functools import partial

import onnx  # noqa: F401 -- qualified native import order
import pytest

from tests.service.minio_field_publication_acceptance import (
    variant_request,
    verify_graph_export,
    verify_saved_graph_description,
)
from tests.service.saved_gnn_output_acceptance import (
    test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training as verify,
)


def live_request(root, variant):
    body, data, _, _ = variant_request(root, variant, saved_gnn=True)
    return body, data


@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars"])
def test_shared_saved_gnn_recipe_metadata_and_export_comparison(tmp_path, variant):
    compare = partial(verify_graph_export, aggregator="sage" if variant.startswith("sage-") else "gat",
                      n_vars=2 if variant == "sage-two-vars" else 1, saved_gnn=True)
    verify(tmp_path, variant, request_factory=live_request, export_checker=compare,
           metadata_checker=verify_saved_graph_description)
