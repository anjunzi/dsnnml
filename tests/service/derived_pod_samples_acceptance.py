"""Shared v8 live-input recipes on the retained D101 candidate, no real S3."""

from functools import partial

import onnx  # noqa: F401 -- qualified native import order
import pytest

from tests.service.derived_pod_output_acceptance import derived_outputs
from tests.service.minio_field_publication_acceptance import (
    variant_request,
    verify_graph_export,
    verify_saved_graph_description,
)
from tests.service.saved_gnn_output_acceptance import (
    test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training as verify,
)


def live_request(root, variant):
    body, data, _, _ = variant_request(root, variant, derived_pod=True)
    return body, data


@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars", "sage-automatic"])
def test_shared_derived_pod_recipe_metadata_and_export_comparison(tmp_path, variant):
    compare = partial(verify_graph_export, aggregator="sage" if variant.startswith("sage-") else "gat",
                      n_vars=2 if variant == "sage-two-vars" else 1, saved_gnn=True, derived_pod=True)
    verify(tmp_path, variant, request_factory=live_request, output_factory=derived_outputs,
           contract_version="v8", variant_scope="graph_derived_pod", metadata_version="v3",
           export_checker=compare, metadata_checker=partial(verify_saved_graph_description, derived_pod=True))
