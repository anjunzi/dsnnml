"""Explicit v8 model candidate qualification; never default main-gate collection."""

import hashlib
import json
from functools import partial

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.test_graph_field_derived_pod_metadata import derived_request
from tests.service.test_s3_derived_pod_publication_contract import derived_pod_configuration
from tests.service.test_s3_publication_service_cpu import MemoryS3


def derived_outputs(root, *, sdk=None, budget=None):
    raw = derived_pod_configuration()
    if budget is not None:
        raw["profile"].update(max_object_bytes=budget, max_publication_bytes=budget)
    path = root / "derived-pod-output.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = sdk or MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def request(root, variant="sage-no-pinn"):
    return derived_request(root, "sage-no-pinn" if variant == "sage-automatic" else variant,
                           None if variant == "sage-automatic" else 2)


def check_description(metadata, body):
    definition = next(n["parameters"]["component_definition"] for n in body["recipe_snapshot"]["nodes"]
                      if n["component"] == "PODReducer")
    assert metadata["pod_definition"] == definition
    assert metadata["pod_configuration"]["n_modes"] == metadata["pod"]["n_modes"]
    assert metadata["pod_configuration"]["field_variables"] == metadata["variables"]["outputs"]


@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars", "sage-automatic"])
def test_v8_actual_derived_pod_publishes_original_bytes_and_recovers_without_training(tmp_path, variant):
    from tests.service.saved_gnn_output_acceptance import (
        test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training as verify,
    )

    verify(tmp_path, variant, request_factory=request, output_factory=derived_outputs,
           contract_version="v8", variant_scope="graph_derived_pod", metadata_version="v3",
           metadata_checker=check_description)


@pytest.mark.parametrize("excluded", ["gpu", "definition", "preset", "pod_definition", "shadow", "incremental", "hpo", "architecture",
                                     "extra_node", "edge", "fmu", "control", "resume", "decoder_parameters", "no_order",
                                     "unversioned", "checksum", "extra_binding", "source_identity", "boolean_alignment"])
def test_v8_selection_preserves_existing_scope_rejections(tmp_path, excluded):
    from tests.service.saved_gnn_output_acceptance import (
        test_v7_selection_does_not_grant_other_routes as verify,
    )

    verify(tmp_path, excluded, request_factory=request, output_factory=derived_outputs)


@pytest.mark.parametrize("fault", ["preset-pod", "pod-shadow", "pod-digest", "wrong-algorithm"])
def test_v8_selection_requires_exact_derived_pod(tmp_path, fault):
    from dsnnml.domain.algorithm_definition import validate_algorithm_definition
    from dsnnml.service.job_manager import JobManager
    from dsnnml.service.runner import DefaultJobRunner, JobContext
    from tests.domain.test_algorithm_definition import draft

    body, _ = request(tmp_path)
    body["order_id"] = "derived-pod-scope"
    outputs, sdk = derived_outputs(tmp_path)
    jobs = tmp_path / "unused-jobs"
    manager = JobManager(jobs, runner=DefaultJobRunner(), s3_outputs=outputs)
    context = JobContext("scope-check", "cpu", jobs, jobs / "events.jsonl", jobs / "card.json")
    try:
        assert outputs.matches(manager, context, body)
        pod = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
        if fault == "preset-pod":
            pod["parameters"] = {"n_modes": 2, "energy_threshold": .99}
        elif fault == "pod-shadow":
            pod["parameters"]["n_modes"] = 2
        elif fault == "pod-digest":
            pod["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
        else:
            pod["parameters"]["component_definition"] = validate_algorithm_definition(draft("DMDReducer"), require_digest=False)
        assert not outputs.matches(manager, context, body)
        assert manager.list() == [] and not sdk.puts and not sdk.objects
    finally:
        manager.shutdown()
        outputs.store.close()


@pytest.mark.parametrize("variant", ["sage-no-pinn", "sage-automatic"])
@pytest.mark.parametrize("role", ["inference_metadata", "manifest"])
def test_v8_multigeneration_retains_partial_bytes_and_refuses_tamper(tmp_path, variant, role):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_metadata_multigeneration_retry_retains_ancestors_partial_objects_and_rejects_tamper as verify,
    )

    verify(tmp_path, output_factory=derived_outputs, request_factory=partial(request, variant=variant), failure_role=role)


@pytest.mark.parametrize("variant", ["sage-no-pinn", "sage-automatic"])
def test_v8_preparation_failure_recovers_original_files_without_training(tmp_path, variant):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_preparation_commit_failure_recovers_original_draft_without_input as verify,
    )

    verify(tmp_path, output_factory=derived_outputs, request_factory=partial(request, variant=variant))


def test_v8_original_total_budget_refuses_retry_and_never_retrains(tmp_path):
    from tests.service.test_s3_graph_field_output_http import (
        test_graph_total_publication_budget_refuses_before_intent_and_never_retrains as verify,
    )

    verify(tmp_path, output_factory=derived_outputs, request_factory=request)


def test_v8_missing_stop_proof_refuses_retry_and_preserves_source(tmp_path):
    from tests.service.saved_gnn_output_acceptance import (
        test_v7_missing_stop_proof_refuses_retry_and_preserves_original as verify,
    )

    verify(tmp_path, output_factory=derived_outputs, request_factory=request)
