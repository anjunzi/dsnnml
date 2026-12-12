"""Explicit independent VAR-03 candidate acceptance, not ordinary collection."""

import hashlib
import json

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.cnn_variant_output_acceptance import (
    test_v5_custom_cnn_original_receipt_and_publication_only_http_retry as _verify_http,
)
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_s3_cnn_saved_lstm_publication_contract import saved_configuration
from tests.service.test_s3_cnn_temporal_output_http import cnn_request
from tests.service.test_s3_publication_service_cpu import MemoryS3


def saved_outputs(root, *, sdk=None, budget=None):
    raw = saved_configuration()
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "saved-lstm-output.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def saved_request(api, source, root):
    body = cnn_request(api, source, root)
    body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(
        custom_request()["graph"]["nodes"][1]["parameters"], epochs=1)
    return body


def test_v6_original_saved_definition_and_publication_only_retry(trained_source, tmp_path):
    _verify_http(trained_source, tmp_path, output_factory=saved_outputs, request_factory=saved_request,
                 version="v6", metadata_version="v3", scope="cnn_saved_lstm")


@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_v6_multigeneration_retry_preserves_original_budget_and_rejects_tamper(trained_source, tmp_path, role):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_three_publication_generations_keep_original_budget_and_refuse_tamper as verify,
    )

    verify(trained_source, tmp_path, role, output_factory=saved_outputs, request_factory=saved_request)


def test_v6_preparation_failure_recovers_without_training(trained_source, tmp_path):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_preparation_commit_failure_recovers_without_source_or_training as verify,
    )

    verify(trained_source, tmp_path, output_factory=saved_outputs, request_factory=saved_request)


@pytest.mark.parametrize("failure", ["budget", "stop_proof"])
def test_v6_budget_or_missing_stop_proof_refuses_retry(trained_source, tmp_path, failure):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_publication_refuses_budget_reset_or_invented_stop as verify,
    )

    verify(trained_source, tmp_path, failure, output_factory=saved_outputs, request_factory=saved_request)


@pytest.mark.parametrize("excluded", ["gpu", "definition", "extra_node", "edge", "fmu", "control", "resume",
                                     "joint", "no_order", "unversioned", "checksum", "extra_binding"])
def test_v6_selection_does_not_grant_other_routes(trained_source, tmp_path, excluded):
    from tests.service.test_s3_cnn_temporal_output_http import (
        test_cnn_output_selection_does_not_grant_other_routes as verify,
    )

    verify(trained_source, tmp_path, excluded, output_factory=saved_outputs, request_factory=saved_request)


def test_v6_saved_scope_does_not_publish_an_otherwise_valid_preset_lstm(trained_source, tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext
    from tests.service.test_cnn_temporal_training import OPTIONS

    outputs, sdk = saved_outputs(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as api:
        request = saved_request(api, trained_source, tmp_path)
    request["order_id"] = "saved-scope-check"
    manager = JobManager(trained_source.parent, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", tmp_path, tmp_path / "events.jsonl", tmp_path / "card.json")
    try:
        assert outputs.matches(manager, context, request)
        request["recipe_snapshot"]["nodes"][1]["parameters"] = dict(OPTIONS, epochs=1)
        assert not outputs.matches(manager, context, request)
        assert not sdk.puts and not sdk.objects
    finally:
        manager.shutdown()
        outputs.store.close()
