"""Qualified CNN output routes remain in ordinary HTTP regression collection.

Reuse the accepted end-to-end fixtures: real one-epoch CPU models and existing
HTTP submission/retry, with only the external S3 SDK replaced by MemoryS3.
"""

from tests.service.cnn_saved_lstm_output_acceptance import (
    test_v6_original_saved_definition_and_publication_only_retry as test_v6_original_saved_definition_and_publication_only_retry,
)
from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as test_v5_custom_cnn_original_receipt_and_publication_only_http_retry,
)
from tests.service.test_cnn_temporal_source import trained_source as trained_source
