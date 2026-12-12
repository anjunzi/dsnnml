"""Test fixture precision; synthetic selection is not production qualification."""

import sqlite3

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service.cnn_temporal_inference_metadata import eligible_order
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service import test_s3_cnn_temporal_publication_contract as cnn
from tests.service import test_s3_temporal_inputs as temporal
from tests.service.test_s3_rom_modal_transaction_cleanup import observe_connections


def test_cnn_admission_fixture_uses_cnn_and_checks_positive_selection(tmp_path, monkeypatch):
    original = S3PublicationService.matches
    observed = []

    def inspect(self, manager, context, order):
        try:
            selected = eligible_order(order)
        except (KeyError, StopIteration, ValueError):
            selected = None
        result = original(self, manager, context, order)
        observed.append((selected is not None, result))
        return result

    monkeypatch.setattr(S3PublicationService, "matches", inspect)
    cnn.test_loading_cnn_temporal_storage_contract_does_not_open_service_admission(tmp_path)
    assert observed == [(True, False), (True, True)]


def test_cnn_admission_fixture_detects_reject_everything_regression(tmp_path, monkeypatch):
    monkeypatch.setattr(S3PublicationService, "matches", lambda *args: False)
    with pytest.raises(AssertionError):
        cnn.test_loading_cnn_temporal_storage_contract_does_not_open_service_admission(tmp_path)


def test_temporal_stop_fault_closes_connection_and_preserves_strict_rejection(tmp_path, monkeypatch):
    case = temporal.test_temporal_s3_recorded_epoch_failure_retries_only_remaining_epoch
    observed = observe_connections(monkeypatch, sqlite3, "connect", case)
    try:
        case(tmp_path, "stop-proof")
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()
