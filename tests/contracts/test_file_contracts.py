from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.acceptance import evaluate_acceptance
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRuntimeResources,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeResult,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
)
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.metrics import MetricResult
from dsnnml.training.report import ModelReportGenerator

CONTRACTS = Path(__file__).parents[2] / "contracts"
ROOT = Path(__file__).parents[2]


def _load_schema(name: str) -> dict[str, Any]:
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


def _matches(schema: Any, value: Any) -> bool:
    try:
        _validate(schema, value)
    except AssertionError:
        return False
    return True


def _validate(schema: Any, value: Any, path: str = "$") -> None:
    if isinstance(schema, bool):
        assert schema, f"{path}: value is forbidden by schema"
        return
    assert isinstance(schema, dict), f"{path}: invalid schema node"
    expected = schema.get("type")
    if expected is not None:
        names = [expected] if isinstance(expected, str) else expected
        checks = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        assert any(checks[name](value) for name in names), (
            f"{path}: expected {names}, got {type(value).__name__}"
        )

    if "const" in schema:
        assert value == schema["const"], f"{path}: expected {schema['const']!r}"
    if "enum" in schema:
        assert value in schema["enum"], f"{path}: unexpected value {value!r}"

    if isinstance(value, str):
        if "minLength" in schema:
            assert len(value) >= schema["minLength"], f"{path}: string is too short"
        if "maxLength" in schema:
            assert len(value) <= schema["maxLength"], f"{path}: string is too long"
        if "pattern" in schema:
            assert re.search(schema["pattern"], value), f"{path}: pattern mismatch"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema:
            assert value >= schema["minimum"], f"{path}: value is below minimum"
        if "maximum" in schema:
            assert value <= schema["maximum"], f"{path}: value is above maximum"

    if isinstance(value, dict):
        missing = set(schema.get("required", ())) - set(value)
        assert not missing, f"{path}: missing required fields {sorted(missing)}"
        for name, child_schema in schema.get("properties", {}).items():
            if name in value:
                _validate(child_schema, value[name], f"{path}.{name}")

        if schema.get("additionalProperties") is False:
            extra = set(value) - set(schema.get("properties", {}))
            assert not extra, f"{path}: unexpected fields {sorted(extra)}"

    if isinstance(value, list):
        if "minItems" in schema:
            assert len(value) >= schema["minItems"], f"{path}: too few items"
        if "maxItems" in schema:
            assert len(value) <= schema["maxItems"], f"{path}: too many items"
        prefix = schema.get("prefixItems", ())
        for index, child_schema in enumerate(prefix):
            if index < len(value):
                _validate(child_schema, value[index], f"{path}[{index}]")
        if "items" in schema:
            for index, item in enumerate(value[len(prefix) :], len(prefix)):
                _validate(schema["items"], item, f"{path}[{index}]")

    if "if" in schema:
        if _matches(schema["if"], value):
            _validate(schema.get("then", {}), value, path)
        elif "else" in schema:
            _validate(schema["else"], value, path)
    for branch in schema.get("allOf", ()):
        _validate(branch, value, path)


def test_dataset_contract_catalog_and_examples_match_public_contracts():
    catalog = json.loads((CONTRACTS / "dataset-contracts.json").read_text(encoding="utf-8"))
    _validate(_load_schema("dataset-contract-catalog.schema.json"), catalog)
    expected = {
        "timeseries-supervised-v1": (
            "parquet",
            ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet",
        ),
        "field-snapshots-v1": (
            "parquet",
            ROOT / "sample_data/minimal_reduction_rom/snapshots_minimal.parquet",
        ),
        "annulus-field-pairs-v1": (
            "npz",
            ROOT / "sample_data/minimal_field_chain/field_training_minimal.npz",
        ),
        "temporal-field-surrogate-v1": (
            "npz",
            ROOT / "sample_data/minimal_field_surrogate/field_surrogate_training_minimal.npz",
        ),
        "continuous-lti-v1": (
            "npz",
            ROOT / "sample_data/minimal_reduction_rom/lti_system_minimal.npz",
        ),
        "rbf-interpolation-v1": (
            "npz",
            ROOT / "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz",
        ),
        "window-anomaly-v1": (
            "npz",
            ROOT / "sample_data/minimal_transformer_anomaly/anomaly_windows_minimal.npz",
        ),
        "grid-supervised-v1": (
            "npz",
            ROOT / "sample_data/minimal_cnn_field/cnn_grids_minimal.npz",
        ),
    }
    expected["same-grid-temporal-v1"] = ("npz", ROOT / "sample_data/minimal_same_grid_temporal/snapshots_minimal.npz")
    expected["offline-control-v1"] = ("npz", ROOT / "sample_data/minimal_sac_simulation/data.npz")
    expected["cnn-grid-sequence-v1"] = ("npz", ROOT / "examples/cnn_temporal_preflight/grid_sequence.npz")
    expected["modal-supervision-npz-v1"] = ("npz", ROOT / "sample_data/minimal_modal_compensation/data.npz")
    expected["window-anomaly-search-v1"] = ("npz", ROOT / "examples/transformer_search/data.npz")
    rows = catalog["contracts"]
    # POD examples materialize immutable bytes in a fresh directory; the HTTP
    # and exchange-schema test covers all five generated examples separately.
    from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS
    catalog_ids = set(expected) | set(POD_DATASET_CONTRACTS)
    assert len(rows) == len({row["contract_id"] for row in rows}) == len(catalog_ids)
    assert {row["contract_id"] for row in rows} == catalog_ids
    modal = next(row for row in rows if row["contract_id"] == "modal-supervision-npz-v1")
    assert modal["consumers"] == ["ModalTruncationCompensator"]
    assert set(modal["required_members"]) == {
        "basis", "mean", "snapshots", "train_rows", "validation_rows", "holdout_rows"}
    search = next(row for row in rows if row["contract_id"] == "window-anomaly-search-v1")
    assert set(search["required_members"]) == {
        "train_windows", "validation_windows", "calibration_windows", "test_windows", "test_labels"}

    version_schema = _load_schema("dataset-version.schema.json")
    assert set(version_schema["properties"]["contract_id"]["enum"]) == catalog_ids
    for contract_id, (format_name, sample_path) in expected.items():
        example_path = CONTRACTS / "examples" / f"dataset-version.{contract_id}.json"
        example = json.loads(example_path.read_text(encoding="utf-8"))
        _validate(version_schema, example)
        artifact = example["artifact"]
        assert example["contract_id"] == contract_id
        assert artifact["format"] == format_name
        assert artifact["size_bytes"] == sample_path.stat().st_size
        assert (
            artifact["checksum"] == "sha256:" + hashlib.sha256(sample_path.read_bytes()).hexdigest()
        )

        wrong_format = json.loads(json.dumps(example))
        wrong_format["artifact"]["format"] = "npz" if format_name == "parquet" else "parquet"
        assert not _matches(version_schema, wrong_format)

        inconsistent_status = json.loads(json.dumps(example))
        inconsistent_status["validation"]["status"] = "failed"
        assert not _matches(version_schema, inconsistent_status)

    sample_manifests = {
        "timeseries-supervised-v1": ROOT
        / "sample_data/minimal_lstm_blackbox/dataset_manifest.json",
        "annulus-field-pairs-v1": ROOT / "sample_data/minimal_field_chain/dataset_manifest.json",
        "temporal-field-surrogate-v1": ROOT
        / "sample_data/minimal_field_surrogate/dataset_manifest.json",
        "rbf-interpolation-v1": ROOT
        / "sample_data/minimal_rbf_reconstruction/dataset_manifest.json",
        "window-anomaly-v1": ROOT
        / "sample_data/minimal_transformer_anomaly/dataset_manifest.json",
        "grid-supervised-v1": ROOT / "sample_data/minimal_cnn_field/dataset_manifest.json",
    }
    for contract_id, manifest_path in sample_manifests.items():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["contract_id"] == contract_id

    grouped = json.loads(
        (ROOT / "sample_data/minimal_reduction_rom/dataset_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert grouped["files"]["snapshots_minimal.parquet"]["contract_id"] == ("field-snapshots-v1")
    assert grouped["files"]["lti_system_minimal.npz"]["contract_id"] == ("continuous-lti-v1")


def test_model_card_contract_distinguishes_anomaly_and_regression_metrics():
    schema = _load_schema("model-card.schema.json")
    detection = dict.fromkeys(("roc_auc", "f1", "precision", "recall", "false_positive_rate"), 0.5)
    card = {
        "schema_version": "1.0", "generated_at": "2026-09-09T00:00:00Z",
        "job_id": "run", "subject_id": "run", "subject_name": "Anomaly detector",
        "architecture": "TransformerAnomalyDetector", "framework": "PyTorch",
        "num_params": 1, "input_variables": ["sensor"],
        "output_variables": ["anomaly_score", "is_anomaly"],
        "normalization": {}, "training": {}, "physics": {}, "artifacts": {},
        "evaluation": {"summary": detection, "per_variable": {}},
    }
    _validate(schema, card)
    assert not _matches(schema, {**card, "architecture": "LSTMBlackbox"})
    from dsnnml.training.evaluation_contract import regression_evaluation

    assert not _matches(schema, {**card, "evaluation": regression_evaluation(card["evaluation"])})
    for invalid in ({"r2": 1, "rmse": 0, "mape": 0, "max_error": 0}, {**detection, "f1": 1.1}):
        assert not _matches(schema, {**card, "evaluation": {"summary": invalid, "per_variable": {}}})


def test_search_version_requires_window_metadata_and_reproducible_fixture(tmp_path):
    import numpy as np
    import pytest

    from scripts.generate_anomaly_search_fixture import generate

    schema = _load_schema("dataset-version.schema.json")
    example = json.loads((CONTRACTS / "examples/dataset-version.window-anomaly-search-v1.json").read_text("utf-8"))
    for field in ("time_metadata", "variables"):
        invalid = json.loads(json.dumps(example))
        if field == "time_metadata":
            invalid.pop(field)
        else:
            invalid[field].pop("inputs")
        assert not _matches(schema, invalid)
    result = generate(tmp_path)
    assert result["validation"]["valid"]
    assert {row["code"] for row in result["validation"]["findings"]} == {
        "SEARCH_PARAMETERS_NOT_PROVIDED", "DATASET_ANOMALY_SEMANTICS_UNVERIFIED"}
    with np.load(tmp_path / "data.npz", allow_pickle=False) as actual:
        with np.load(ROOT / "examples/transformer_search/data.npz", allow_pickle=False) as expected:
            assert set(actual.files) == set(expected.files)
            for name in actual.files:
                np.testing.assert_array_equal(actual[name], expected[name])
    with pytest.raises(FileExistsError):
        generate(tmp_path)


def test_dataset_validation_report_example_matches_public_contract():
    report = json.loads(
        (CONTRACTS / "examples/dataset-validation-report.annulus-field-pairs-v1.json").read_text(
            encoding="utf-8"
        )
    )

    _validate(_load_schema("dataset-validation-report.schema.json"), report)
    assert (
        report["artifact_checksum"]
        == "sha256:"
        + hashlib.sha256(
            (ROOT / "sample_data/minimal_field_chain/field_training_minimal.npz").read_bytes()
        ).hexdigest()
    )


def test_model_card_matches_public_file_contract(tmp_path):
    model = torch.nn.Linear(2, 1)
    metrics = MetricResult(
        r2=0.98,
        rmse=0.1,
        mape=0.01,
        max_error=0.2,
        per_variable={
            "thrust": {
                "r2": 0.98,
                "rmse": 0.1,
                "mae": 0.08,
                "mape": 0.01,
                "max_error": 0.2,
            }
        },
    )
    generator = ModelReportGenerator()
    card = generator.generate(
        model=model,
        metrics=metrics,
        job_id="job-contract",
        subject_id="subject-contract",
        architecture="Linear",
        input_variables=["x1", "x2"],
        output_variables=["thrust"],
    )
    path = generator.save(card, tmp_path / "card.json")

    _validate(
        _load_schema("model-card.schema.json"),
        json.loads(path.read_text(encoding="utf-8")),
    )


def test_acceptance_result_matches_public_file_contract():
    result = evaluate_acceptance(
        [],
        {"r2": 0.91},
    )

    _validate(_load_schema("acceptance-result.schema.json"), result)


def test_v2_acceptance_result_matches_public_file_contract():
    result = evaluate_acceptance(
        [
            {
                "criterion_id": "overall-r2",
                "metric": "r2",
                "operator": "gte",
                "threshold": 0.9,
                "scope": "end_to_end",
                "unit": "1",
                "required": True,
            },
            {
                "criterion_id": "outlet-rmse",
                "metric": "rmse",
                "operator": "lte",
                "threshold": 2.0,
                "scope": "output.outlet_temperature",
                "unit": "K",
                "required": False,
            },
        ],
        {"r2": 0.91, "sample_count": 20, "dataset_version": "holdout-v3"},
        {
            "evaluation": {
                "per_variable": {
                    "outlet_temperature": {"rmse": 1.5},
                }
            }
        },
        variable_units={"outlet_temperature": "K"},
    )

    _validate(_load_schema("acceptance-result.schema.json"), result)


def test_each_training_event_matches_public_file_contract(tmp_path):
    path = tmp_path / "events.jsonl"
    with TrainingLogger(
        path,
        job_id="job-contract",
        subject_id="subject-contract",
    ) as logger:
        logger.run_start(
            epochs=1,
            lr=1e-3,
            device="cpu",
            num_params=3,
            output_variables=["thrust"],
        )
        logger.epoch({"epoch": 1, "train_loss": 0.2})
        logger.stage_start("stage-1", "network", "Linear")
        logger.stage_end("stage-1", "network", "Linear")
        logger.run_end(best_epoch=1, best_val_loss=0.2)

    schema = _load_schema("training-event.schema.json")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert {event["event"] for event in events} == {
        "run_start",
        "epoch",
        "stage_start",
        "stage_end",
        "run_end",
    }
    for event in events:
        _validate(schema, event)


def test_stage_manifest_matches_public_file_contract(tmp_path):
    store = StageManifestStore(tmp_path / "stages")
    context = NodeExecutionContext(
        component="Linear",
        node_id="network",
        stage_id="stage-1",
        execution_fingerprint="f" * 64,
    )
    store.started(context)
    store.succeeded(
        context,
        NodeExecutionResult(metrics={"r2": 0.98}, outputs={"prediction": [1.0]}),
    )
    failed_context = NodeExecutionContext(
        component="Linear",
        node_id="network-timeout",
        stage_id="stage-2",
        execution_fingerprint="e" * 64,
    )
    store.started(failed_context)
    error = RuntimeError("node timeout")
    error.process_termination = {
        "reason": "node_timeout",
        "requested_scope": "process_tree",
        "attempted_backend": "windows_job_object",
        "backend": "windows_job_object",
        "tree_termination_succeeded": True,
        "process_terminated": True,
        "exitcode": 1,
        "error": "",
    }
    store.failed(failed_context, error)

    manifests = store.list()
    assert len(manifests) == 2
    schema = _load_schema("stage-manifest.schema.json")
    for manifest in manifests:
        _validate(schema, manifest)


def test_node_execution_envelope_matches_public_file_contract():
    envelope = NodeExecutionEnvelope(
        graph_id="field-graph",
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        input_ports=("snapshots",),
        output_ports=("coefficients",),
        inputs={"snapshots": ArtifactRef.from_value({"artifact_id": "dataset", "version": "v1"})},
        parameters={"n_modes": 8},
        execution_fingerprint="f" * 64,
    )

    _validate(
        _load_schema("node-execution-envelope.schema.json"),
        envelope.to_dict(),
    )


def test_node_execution_request_matches_public_file_contract(tmp_path):
    envelope = NodeExecutionEnvelope(
        graph_id="field-graph",
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        output_ports=("coefficients",),
        execution_fingerprint="f" * 64,
    )
    request = NodeExecutionRequest(
        request_id="field-graph:pod:1",
        envelope=envelope,
        runtime=NodeRuntimeResources.from_local_workspace("run-1", tmp_path),
    )

    _validate(
        _load_schema("node-execution-request.schema.json"),
        request.to_dict(),
    )


def test_remote_node_messages_match_versioned_file_contracts():
    source = ArtifactRef(
        artifact_id="dataset",
        uri="s3://dsnnml-contract/run-1/dataset.npz",
        checksum="sha256:" + "a" * 64,
        version="1.0",
    )
    request = NodeExecutionRequest(
        request_id="run-1:stage-1:pod",
        envelope=NodeExecutionEnvelope(
            graph_id="field-graph",
            component="PODReducer",
            node_id="pod",
            stage_id="stage-1",
            input_ports=("snapshots",),
            output_ports=("coefficients",),
            inputs={"snapshots": source},
            execution_fingerprint="f" * 64,
        ),
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="s3://dsnnml-contract/run-1/workspace.json",
        ),
    )
    task = RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="s3://dsnnml-contract/run-1/stage-1/pod/",
        created_at="2026-08-04T12:00:00+08:00",
    )
    result = RemoteNodeResult(
        request_id=request.request_id,
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        output_artifacts={
            "coefficients": ArtifactRef(
                artifact_id="coefficients",
                uri="s3://dsnnml-contract/run-1/stage-1/pod/coefficients.pt",
                kind="stage_output",
                checksum="sha256:" + "b" * 64,
            )
        },
    )
    status = RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=3,
        state=RemoteNodeState.SUCCEEDED,
        occurred_at="2026-08-04T12:05:00+08:00",
        progress=1.0,
        result=result,
    )
    cancel = RemoteNodeCancelRequest(
        cancel_id="cancel-run-1-pod-attempt-1",
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        reason="user requested cancellation",
        requested_at="2026-08-04T12:01:00+08:00",
    )

    for schema_name, value in (
        ("remote-node-task.schema.json", task.to_dict()),
        ("remote-node-status.schema.json", status.to_dict()),
        ("remote-node-cancel.schema.json", cancel.to_dict()),
    ):
        _validate(_load_schema(schema_name), value)
