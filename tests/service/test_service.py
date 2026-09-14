# tests/service/test_service.py
"""薄制御面 FastAPI 集成测试。

用注入的「快速 fake runner」替代真实训练（数毫秒写出 events.jsonl + card.json），
以 TestClient 全链路验证服务面：受理→后台执行→状态流转→产物配信→SSE。
真实训练链路另由 scripts/train_from_parquet.py 检收，本测试不触发它。
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager, JobStatus
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import JobContext


class _LineageRetryRunner:
    """Write one reusable POD stage, then fail the source run after the stage."""

    def __init__(self):
        self.node_calls = 0

    def __call__(self, ctx: JobContext) -> dict:
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import (
            ComponentKind,
            ComponentNode,
            ExecutionPlanner,
            GraphEdge,
            ModelGraph,
        )
        from dsnnml.service.node_runner import (
            FunctionNodeRunner,
            NodeExecutionResult,
            NodeRunnerRegistry,
        )
        from dsnnml.service.stage_manifest import StageManifestStore

        graph = ModelGraph(
            graph_id="retry-lineage",
            name="retry lineage",
            nodes=(
                ComponentNode("pod", "PODReducer", ComponentKind.REDUCTION),
                ComponentNode(
                    "network",
                    "GNNTopologyModel",
                    ComponentKind.NEURAL_NETWORK,
                    trainable=True,
                ),
                ComponentNode(
                    "decoder",
                    "PODDecoder",
                    ComponentKind.RECONSTRUCTION,
                ),
            ),
            edges=(
                GraphEdge("pod", "network"),
                GraphEdge("network", "decoder"),
            ),
            output_node="decoder",
        )
        profile = GraphExecutionProfile.compile(
            graph,
            ExecutionPlanner.build(graph),
        )
        checkpoint = ctx.job_dir / "checkpoints" / "pod.pt"

        def execute(_context):
            self.node_calls += 1
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_bytes(f"pod-{self.node_calls}".encode())
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            return NodeExecutionResult(
                artifacts={"checkpoint": str(checkpoint)},
                outputs={
                    "stage_state": {
                        "schema_version": "1.0",
                        "component": "PODReducer",
                        "checkpoint_sha256": digest,
                    }
                },
            )

        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("PODReducer", execute))
        store = StageManifestStore(
            ctx.job_dir / "stages",
            restore_sources=list(
                ctx.extra.get("stage_restore_sources") or []
            ),
        )
        result = registry.execute(
            profile,
            "PODReducer",
            execution_fingerprint="a" * 64,
            observer=store,
        )
        if not ctx.extra.get("stage_restore_sources"):
            raise RuntimeError("fail after reusable stage")
        resume_sources = list(ctx.extra.get("run_resume_sources") or [])
        return {
            "cache_hit": result.cache_hit,
            "resume_source_job_id": (
                resume_sources[0][0] if resume_sources else ""
            ),
            "resume_source_dir": (
                str(resume_sources[0][1]) if resume_sources else ""
            ),
        }


class _BlockingRunner:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def __call__(self, ctx: JobContext) -> dict:
        self.calls.append(ctx.job_id)
        self.started.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("blocking test runner timed out")
        return {"released": True}


class _CooperativeRunner:
    def __init__(self):
        self.started = threading.Event()

    def __call__(self, ctx: JobContext) -> dict:
        self.started.set()
        while True:
            if ctx.cancellation_token is not None:
                ctx.cancellation_token.raise_if_requested(
                    "cooperative_test_loop"
                )
            time.sleep(0.005)


class _ArtifactBlockingRunner:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, ctx: JobContext) -> dict:
        ctx.card_path.write_text('{"partial": true}', encoding="utf-8")
        ctx.model_path.parent.mkdir(parents=True, exist_ok=True)
        ctx.model_path.write_bytes(b"partial-onnx")
        for relative in (
            Path("primary/card.json"),
            Path("auxiliary/card.json"),
            Path("auxiliary/onnx/reconstruct.onnx"),
        ):
            target = ctx.job_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("partial", encoding="utf-8")
        checkpoint = ctx.job_dir / "checkpoints" / "best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"recoverable-checkpoint")
        self.started.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("artifact blocking runner timed out")
        return {"partial": True}


def _fake_runner(ctx: JobContext) -> dict:
    """秒级写出与真实 runner 同形状的产物。"""
    ctx.events_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        {"event": "run_start", "job_id": ctx.job_id, "epochs": 2},
        {"event": "epoch", "epoch": 1, "val_loss": 0.5},
        {"event": "epoch", "epoch": 2, "val_loss": 0.3},
        {"event": "run_end", "best_epoch": 2, "best_val_loss": 0.3},
    ]
    with ctx.events_path.open("w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln, ensure_ascii=False) + "\n")
    ctx.card_path.write_text(
        json.dumps({"job_id": ctx.job_id, "schema_version": "1.0", "r2": 0.91}),
        encoding="utf-8",
    )
    return {"best_epoch": 2, "best_val_loss": 0.3, "r2": 0.91}


def _failing_runner(ctx: JobContext) -> dict:
    raise RuntimeError("boom")


def _process_success_runner(ctx: JobContext) -> dict:
    ctx.card_path.write_text('{"isolated": true}', encoding="utf-8")
    return {"child_pid": os.getpid()}


def _process_cooperative_runner(ctx: JobContext) -> dict:
    (ctx.job_dir / "process-started").write_text("ready", encoding="utf-8")
    while True:
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested(
                "isolated_cooperative_loop"
            )
        time.sleep(0.01)


def _process_uncooperative_runner(ctx: JobContext) -> dict:
    ctx.card_path.write_text('{"partial": true}', encoding="utf-8")
    ctx.model_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.model_path.write_bytes(b"partial-process-onnx")
    (ctx.job_dir / "process-started").write_text("ready", encoding="utf-8")
    while True:
        time.sleep(0.05)


def _process_tree_runner(ctx: JobContext) -> dict:
    heartbeat = ctx.job_dir / "grandchild-heartbeat"
    script = (
        "import pathlib, sys, time\n"
        "path = pathlib.Path(sys.argv[1])\n"
        "for _ in range(400):\n"
        "    path.write_text(str(time.monotonic()), encoding='utf-8')\n"
        "    time.sleep(0.05)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(heartbeat)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (ctx.job_dir / "grandchild-pid").write_text(
        str(child.pid),
        encoding="utf-8",
    )
    (ctx.job_dir / "process-started").write_text("ready", encoding="utf-8")
    while True:
        time.sleep(0.05)


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "subject.yaml"
    p.write_text("subject_id: demo\n", encoding="utf-8")
    return p


@pytest.fixture
def client(tmp_path):
    app = create_app(jobs_dir=tmp_path / "jobs", runner=_fake_runner, max_workers=1)
    with TestClient(app) as c:
        yield c


def _wait_terminal(client, job_id, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r = client.get(f"/jobs/{job_id}")
        if r.json()["status"] in ("succeeded", "failed", "canceled"):
            return r.json()
        time.sleep(0.02)
    raise AssertionError(f"任务未在 {timeout}s 内进入终态")


def _wait_path(path: Path, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"文件未在 {timeout}s 内生成: {path}")


class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_unknown_job_stages_returns_404(self, client):
        response = client.get("/jobs/missing/stages")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "JOB_NOT_FOUND"
        assert response.json()["error"]["location"]["field"] == "job_id"


class TestOpenApiContract:
    def test_structured_error_responses_are_documented(self, client):
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]

        assert set(paths["/jobs"]["post"]["responses"]) >= {
            "202", "400", "409", "422"
        }
        assert set(paths["/production-orders"]["post"]["responses"]) >= {
            "202", "400", "409", "422"
        }
        assert set(paths["/jobs/{job_id}/retry"]["post"]["responses"]) >= {
            "202", "400", "404", "409", "422"
        }
        assert set(paths["/jobs/{job_id}/cancel"]["post"]["responses"]) >= {
            "200", "404", "409", "422"
        }
        assert set(paths["/jobs/{job_id}/card"]["get"]["responses"]) >= {
            "200", "404", "409"
        }
        assert set(paths["/jobs/{job_id}/model"]["get"]["responses"]) >= {
            "200", "404", "409"
        }
        assert set(paths["/jobs/{job_id}/bundle"]["get"]["responses"]) >= {
            "200", "404", "409"
        }
        assert "404" in paths["/jobs/{job_id}"]["get"]["responses"]
        response_schema = paths["/jobs"]["post"]["responses"]["400"][
            "content"
        ]["application/json"]["schema"]
        assert response_schema["$ref"].endswith("/ApiErrorResponse")
        production_order_schema = schema["components"]["schemas"][
            "ProductionOrderSubmit"
        ]
        assert "config_path" not in production_order_schema["required"]
        validation_schema = schema["components"]["schemas"][
            "ModelGraphValidationResult"
        ]
        assert "requires_legacy_config" in validation_schema["properties"]

    def test_core_api_fields_include_openapi_descriptions(self, client):
        schema = client.get("/openapi.json").json()
        component_schemas = schema["components"]["schemas"]
        documented_models = (
            "JobSubmit",
            "JobRef",
            "JobRetryRequest",
            "JobRetryRef",
            "JobCancelRequest",
            "JobCancelRef",
            "ArtifactQuarantineEntry",
            "ArtifactQuarantine",
            "JobInfo",
            "JobList",
            "Health",
            "ComputeDeviceInfo",
            "ComputeDeviceCatalog",
            "AcceptanceMetricCapability",
            "AcceptanceMetricCatalog",
            "ErrorLocation",
            "ApiError",
            "ApiErrorResponse",
            "ModelGraphValidationRequest",
            "ModelGraphValidationResult",
            "ComponentPortCapability",
            "ComponentNodeContractCapability",
            "ComponentCapabilityItem",
            "ComponentCatalog",
            "AcceptanceCriterionSubmit",
            "ProductionOrderSubmit",
            "ProductionOrderRef",
            "ProductionOrderList",
        )

        missing = []
        for model_name in documented_models:
            for field_name, field_schema in component_schemas[model_name][
                "properties"
            ].items():
                if not field_schema.get("description", "").strip():
                    missing.append(f"{model_name}.{field_name}")

        assert missing == []
        config_description = component_schemas["ProductionOrderSubmit"][
            "properties"
        ]["config_path"]["description"]
        assert "显式 POD→GNN→Decoder" in config_description
        assert "均应省略" in config_description


class TestModelGraphContract:
    @staticmethod
    def _production_order_payload(cfg_file, **changes):
        payload = {
            "name": "Engine blackbox order",
            "recipe_snapshot": {
                "graph_id": "blackbox-v1",
                "name": "Blackbox",
                "nodes": [
                    {
                        "node_id": "network",
                        "component": "LSTMBlackbox",
                        "kind": "neural_network",
                        "trainable": True,
                    }
                ],
                "output_node": "network",
            },
            "config_path": str(cfg_file),
            "data_bindings": {"training_data": "dataset-v2"},
            "acceptance_criteria": {"r2": 0.98},
        }
        payload.update(changes)
        return payload

    def test_production_order_rejects_unknown_acceptance_metric(
        self,
        client,
        cfg_file,
    ):
        payload = self._production_order_payload(
            cfg_file,
            acceptance_criteria={"mystery_score": 1.0},
        )

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "PRODUCTION_ORDER_INVALID"
        assert error["location"]["field"] == "acceptance_criteria"
        assert "r2" in error["details"]["supported_metrics"]

    @pytest.mark.parametrize(
        "threshold, expected_status, publishable",
        [(0.9, "passed", True), (0.95, "failed", False)],
    )
    def test_acceptance_is_reported_without_changing_successful_run_status(
        self,
        client,
        cfg_file,
        threshold,
        expected_status,
        publishable,
    ):
        payload = self._production_order_payload(
            cfg_file,
            acceptance_criteria={"r2_min": threshold},
        )
        submitted = client.post("/production-orders", json=payload)
        assert submitted.status_code == 202, submitted.text

        info = _wait_terminal(client, submitted.json()["job_id"])

        assert info["status"] == "succeeded"
        assert info["acceptance_status"] == expected_status
        assert info["acceptance"]["publishable"] is publishable
        assert info["summary"]["acceptance_status"] == expected_status
        assert info["acceptance"]["criteria"][0]["actual"] == 0.91
        card = client.get(f"/jobs/{info['job_id']}/card").json()
        assert card["acceptance"] == info["acceptance"]
        if expected_status == "failed":
            assert info["acceptance"]["error"]["code"] == "ACCEPTANCE_FAILED"

    def test_v2_acceptance_order_is_persisted_and_evaluated(self, client, cfg_file):
        criteria = [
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
        ]
        payload = self._production_order_payload(
            cfg_file,
            acceptance_criteria=criteria,
            data_bindings={
                "training_data": {
                    "artifact_id": "dataset-v2",
                    "metadata": {
                        "variable_units": {"outlet_temperature": "K"},
                    },
                }
            },
        )

        submitted = client.post("/production-orders", json=payload)
        assert submitted.status_code == 202, submitted.text
        info = _wait_terminal(client, submitted.json()["job_id"])
        order = client.get(
            f"/production-orders/{submitted.json()['order_id']}"
        ).json()["order"]

        assert order["acceptance_criteria"] == criteria
        assert info["status"] == "succeeded"
        assert info["acceptance_status"] == "passed"
        assert info["acceptance"]["criteria_version"] == "v2"
        assert info["acceptance"]["schema_version"] == "2.0"
        assert info["acceptance"]["optional_warning_criteria"] == [
            "outlet-rmse"
        ]

    def test_acceptance_metric_catalog_exposes_scope_and_unit_rules(self, client):
        response = client.get("/capabilities/acceptance-metrics")

        assert response.status_code == 200
        payload = response.json()
        metrics = {item["metric"]: item for item in payload["metrics"]}
        assert payload["schema_version"] == "1.0"
        assert payload["criteria_versions"] == ["v1", "v2"]
        assert metrics["r2"]["fixed_unit"] == "1"
        assert metrics["rmse"]["unit_policy"] == "output_variable"
        assert metrics["rmse"]["supported_scopes"] == ["output.*"]

    def test_component_catalog_marks_runtime_readiness(self, client):
        r = client.get("/capabilities/components")
        assert r.status_code == 200
        payload = r.json()
        assert payload["schema_version"] == "1.2"
        components = {item["component"]: item for item in payload["components"]}
        assert components["LSTMBlackbox"]["status"] == "production"
        assert components["FieldSurrogate"]["status"] == "production"
        assert components["FieldSurrogate"]["trainable"] is True
        assert components["LSTMBlackbox"]["export_formats"] == ["onnx"]
        assert components["LSTMBlackbox"]["planned_formats"] == ["fmu"]
        assert components["LSTMBlackbox"]["readiness_checks"] == [
            "fmu_emulation"
        ]
        assert components["FieldSurrogate"]["export_formats"] == ["onnx"]
        assert components["FieldSurrogate"]["planned_formats"] == ["fmu"]
        assert components["DMDReducer"]["status"] == "production"
        assert components["KrylovReducer"]["status"] == "production"
        assert (
            components["BalancedTruncationReducer"]["status"]
            == "production"
        )
        assert components["PINNConstraint"]["training_only"] is True

        pod = components["PODReducer"]
        assert isinstance(pod["parameters"], dict)
        assert isinstance(pod["parameter_schema"], dict)
        assert isinstance(pod["default_parameters"], dict)
        contracts = {item["contract_id"]: item for item in pod["node_contracts"]}
        assert contracts["standalone_reduction"]["output_ports"][0]["name"] == (
            "bundle"
        )
        assert contracts["staged_field_encoder"]["output_ports"][0]["name"] == (
            "coefficients"
        )
        assert components["RBFLifter"]["status"] == "production"
        assert components["RBFLifter"]["node_contracts_complete"] is True
        assert components["RBFLifter"]["export_formats"] == ["onnx"]

    def test_validate_staged_model_graph(self, client):
        graph = {
            "graph_id": "demo",
            "name": "POD plus LSTM",
            "training_mode": "staged",
            "nodes": [
                {"node_id": "pod", "component": "PODReducer", "kind": "reduction"},
                {
                    "node_id": "network",
                    "component": "LSTMBlackbox",
                    "kind": "neural_network",
                    "trainable": True,
                },
            ],
            "edges": [{"source_node": "pod", "target_node": "network"}],
            "output_node": "network",
        }
        r = client.post("/model-graphs/validate", json={"graph": graph})
        assert r.status_code == 200
        body = r.json()
        assert body["valid"] is True
        assert len(body["execution_plan"]["stages"]) == 2
        assert body["production_ready"] is False
        assert body["readiness_errors"]

    def test_validate_production_ready_blackbox(self, client):
        graph = {
            "graph_id": "ready",
            "name": "Ready blackbox",
            "nodes": [
                {
                    "node_id": "network",
                    "component": "LSTMBlackbox",
                    "kind": "neural_network",
                    "trainable": True,
                }
            ],
            "output_node": "network",
        }
        r = client.post("/model-graphs/validate", json={"graph": graph})
        assert r.status_code == 200
        assert r.json()["valid"] is True
        assert r.json()["production_ready"] is True
        assert r.json()["execution_shape"] == "blackbox"
        assert r.json()["requires_legacy_config"] is True
        delivery = r.json()["delivery_capability"]
        assert delivery["downloadable_formats"] == ["onnx"]
        assert delivery["planned_formats"] == ["fmu"]
        assert delivery["readiness_checks"] == ["fmu_emulation"]

    def test_validate_complete_blackbox_does_not_require_legacy_config(
        self,
        client,
    ):
        graph = {
            "graph_id": "graph-native-blackbox",
            "name": "Graph-native blackbox",
            "nodes": [
                {
                    "node_id": "network",
                    "component": "LSTMBlackbox",
                    "kind": "neural_network",
                    "trainable": True,
                    "input_ports": ["training_data"],
                    "output_ports": ["predictions"],
                    "parameters": {
                        "input_variables": ["speed", "fuel"],
                        "output_variables": ["thrust"],
                    },
                }
            ],
            "output_node": "network",
        }

        response = client.post(
            "/model-graphs/validate",
            json={"graph": graph},
        )

        assert response.status_code == 200
        assert response.json()["production_ready"] is True
        assert response.json()["requires_legacy_config"] is False

    def test_complete_blackbox_ignores_unneeded_legacy_config_path(
        self,
        client,
    ):
        payload = {
            "name": "Graph-native blackbox",
            "recipe_snapshot": {
                "graph_id": "graph-native-blackbox",
                "name": "Graph-native blackbox",
                "nodes": [
                    {
                        "node_id": "network",
                        "component": "LSTMBlackbox",
                        "kind": "neural_network",
                        "trainable": True,
                        "input_ports": ["training_data"],
                        "output_ports": ["predictions"],
                        "parameters": {
                            "input_variables": ["speed", "fuel"],
                            "output_variables": ["thrust"],
                        },
                    }
                ],
                "output_node": "network",
            },
            "config_path": "/obsolete/not-mounted.yaml",
            "data_bindings": {
                "network.training_data": {
                    "artifact_id": "dataset-v1",
                    "uri": "s3://bucket/data.parquet",
                    "format": "parquet",
                }
            },
        }

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 202
        info = _wait_terminal(client, response.json()["job_id"])
        assert info["status"] == "succeeded"
        assert info["config_path"] == ""

    def test_blackbox_order_without_legacy_config_is_rejected(self, client):
        payload = self._production_order_payload("unused")
        payload.pop("config_path")

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "EXECUTION_CONFIG_REQUIRED"
        )
        assert response.json()["error"]["location"]["field"] == "config_path"

    def test_production_order_rejects_unavailable_fmu(self, client, cfg_file):
        payload = self._production_order_payload(cfg_file)
        payload["requested_delivery_format"] = "fmu"

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "DELIVERY_FORMAT_UNSUPPORTED"
        )
        assert response.json()["error"]["location"]["field"] == (
            "requested_delivery_format"
        )

    def test_requested_onnx_rejects_disabled_export(self, client, cfg_file):
        payload = self._production_order_payload(cfg_file)
        payload["requested_delivery_format"] = "onnx"
        payload["overrides"] = {"export_onnx": False}

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == (
            "DELIVERY_FORMAT_UNSUPPORTED"
        )

    def test_production_order_returns_and_persists_delivery_capability(
        self, client, cfg_file
    ):
        payload = self._production_order_payload(cfg_file)
        payload["requested_delivery_format"] = "onnx"

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 202
        body = response.json()
        assert body["delivery_capability"]["downloadable_formats"] == ["onnx"]
        saved = client.get(f"/production-orders/{body['order_id']}").json()
        assert saved["order"]["requested_delivery_format"] == "onnx"

    def test_invalid_model_graph_returns_structured_errors(self, client):
        graph = {
            "graph_id": "bad",
            "name": "Bad",
            "nodes": [
                {"node_id": "a", "component": "A", "kind": "transform"},
            ],
            "output_node": "missing",
        }
        r = client.post("/model-graphs/validate", json={"graph": graph})
        assert r.status_code == 200
        assert r.json()["valid"] is False
        assert any("output_node" in error for error in r.json()["errors"])
        assert r.json()["error_items"][0]["code"] == "GRAPH_INVALID"
        assert r.json()["error_items"][0]["location"]["field"] == "graph"

    def test_unified_production_order_persists_recipe_snapshot(
        self, client, cfg_file
    ):
        r = client.post(
            "/production-orders",
            json=self._production_order_payload(cfg_file),
        )
        assert r.status_code == 202
        ref = r.json()
        assert ref["order_id"].startswith("po-")

        saved = client.get(f"/production-orders/{ref['order_id']}")
        assert saved.status_code == 200
        body = saved.json()
        assert body["order"]["output_asset_count"] == 1
        assert body["order"]["recipe_snapshot"]["graph_id"] == "blackbox-v1"
        assert body["job"]["order_id"] == ref["order_id"]
        assert len(body["jobs"]) == 1

    def test_production_order_accepts_graph_native_artifact_binding(
        self, client, cfg_file, tmp_path
    ):
        dataset = tmp_path / "training.parquet"
        dataset.write_bytes(b"placeholder")
        payload = self._production_order_payload(cfg_file)
        payload["recipe_snapshot"]["nodes"][0]["input_ports"] = ["training_data"]
        payload["data_bindings"] = {
            "network.training_data": {
                "artifact_id": "dataset-v4",
                "uri": dataset.as_uri(),
                "kind": "dataset",
                "format": "parquet",
                "version": "v4",
            }
        }

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 202, response.text
        saved = client.get(
            f"/production-orders/{response.json()['order_id']}"
        ).json()
        binding = saved["order"]["data_bindings"]["network.training_data"]
        assert binding["artifact_id"] == "dataset-v4"
        assert binding["uri"] == dataset.as_uri()

    def test_production_order_rejects_missing_graph_input_binding(
        self, client, cfg_file
    ):
        payload = self._production_order_payload(cfg_file)
        payload["recipe_snapshot"]["nodes"][0]["input_ports"] = ["training_data"]
        payload["data_bindings"] = {}

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        assert "network.training_data" in response.text

    def test_production_order_rejects_non_production_shape_with_stable_code(
        self, client, cfg_file
    ):
        payload = self._production_order_payload(cfg_file)
        payload["recipe_snapshot"] = {
            "graph_id": "not-ready",
            "name": "Unsupported staged graph",
            "nodes": [
                {
                    "node_id": "pod",
                    "component": "PODReducer",
                    "kind": "reduction",
                },
                {
                    "node_id": "network",
                    "component": "LSTMBlackbox",
                    "kind": "neural_network",
                    "trainable": True,
                },
            ],
            "edges": [{"source_node": "pod", "target_node": "network"}],
            "output_node": "network",
        }

        response = client.post("/production-orders", json=payload)

        assert response.status_code == 422
        assert response.json()["error"]["code"] == "GRAPH_NOT_PRODUCTION_READY"
        assert response.json()["error"]["location"]["field"] == "recipe_snapshot"

    def test_production_order_list_and_idempotent_retry(self, client, cfg_file):
        payload = self._production_order_payload(
            cfg_file,
            idempotency_key="frontend-submit-001",
        )
        first = client.post("/production-orders", json=payload)
        second = client.post("/production-orders", json=payload)

        assert first.status_code == 202
        assert second.status_code == 202
        assert first.json()["order_id"] == second.json()["order_id"]
        assert first.json()["job_id"] == second.json()["job_id"]
        assert first.json()["idempotent_replay"] is False
        assert second.json()["idempotent_replay"] is True

        listed = client.get("/production-orders")
        assert listed.status_code == 200
        order_ids = {
            item["order"]["order_id"] for item in listed.json()["orders"]
        }
        assert first.json()["order_id"] in order_ids

    def test_idempotency_key_rejects_different_request(self, client, cfg_file):
        first = self._production_order_payload(
            cfg_file,
            idempotency_key="frontend-submit-conflict",
        )
        second = self._production_order_payload(
            cfg_file,
            idempotency_key="frontend-submit-conflict",
            acceptance_criteria={"r2": 0.99},
        )
        assert client.post("/production-orders", json=first).status_code == 202
        conflict = client.post("/production-orders", json=second)
        assert conflict.status_code == 409
        assert "idempotency_key" in conflict.json()["detail"]
        assert conflict.json()["error"]["code"] == "ORDER_CONFLICT"

    def test_graph_native_order_idempotency_without_config(
        self,
        client,
        tmp_path,
    ):
        snapshots = tmp_path / "native-snapshots.parquet"
        snapshots.write_bytes(b"placeholder")
        payload = {
            "name": "Native POD",
            "recipe_snapshot": {
                "graph_id": "native-pod-idempotent",
                "name": "Native POD",
                "nodes": [
                    {
                        "node_id": "reducer",
                        "component": "PODReducer",
                        "kind": "reduction",
                        "input_ports": ["snapshots"],
                    }
                ],
                "output_node": "reducer",
            },
            "data_bindings": {
                "reducer.snapshots": {
                    "artifact_id": "native-snapshots-v1",
                    "uri": snapshots.as_uri(),
                    "kind": "dataset",
                    "format": "parquet",
                }
            },
            "idempotency_key": "native-pod-submit",
        }

        first = client.post("/production-orders", json=payload)
        second = client.post("/production-orders", json=payload)

        assert first.status_code == 202, first.text
        assert second.status_code == 202, second.text
        assert second.json()["idempotent_replay"] is True
        assert second.json()["order_id"] == first.json()["order_id"]
        assert second.json()["job_id"] == first.json()["job_id"]

    def test_explicit_order_id_is_immutable(self, client, cfg_file):
        first = self._production_order_payload(
            cfg_file,
            order_id="po-client-owned",
        )
        changed = self._production_order_payload(
            cfg_file,
            order_id="po-client-owned",
            data_bindings={"training_data": "dataset-v3"},
        )
        created = client.post("/production-orders", json=first)
        replay = client.post("/production-orders", json=first)
        conflict = client.post("/production-orders", json=changed)

        assert created.status_code == 202
        assert replay.status_code == 202
        assert replay.json()["idempotent_replay"] is True
        assert conflict.status_code == 409
        assert "immutable" in conflict.json()["detail"]

    def test_order_id_rejects_path_traversal(self, client, cfg_file):
        payload = self._production_order_payload(
            cfg_file,
            order_id="../escape",
        )
        assert client.post("/production-orders", json=payload).status_code == 422
        assert client.get("/production-orders/invalid!id").status_code == 404


class TestProductionOrderAdmission:
    @staticmethod
    def _request():
        return {
            "order": {
                "order_id": "atomic-order",
                "name": "Atomic admission",
                "recipe_snapshot": {
                    "graph_id": "atomic-pod",
                    "name": "POD",
                    "nodes": [{
                        "node_id": "pod",
                        "component": "PODReducer",
                        "kind": "reduction",
                        "input_ports": ["snapshots"],
                    }],
                    "output_node": "pod",
                },
            },
            "config_path": None,
            "idempotency_key": "atomic-submit",
        }

    def test_dispatch_failure_is_durable_and_only_explicit_retry_runs(
        self, tmp_path, monkeypatch
    ):
        calls = []
        manager = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        try:
            with monkeypatch.context() as patch:
                def fail_dispatch(*_args, **_kwargs):
                    raise RuntimeError("queue unavailable")

                patch.setattr(manager._pool, "submit", fail_dispatch)
                with pytest.raises(RuntimeError, match="queue unavailable"):
                    manager.submit_production_order(**self._request())

            failed, _, replayed = manager.submit_production_order(**self._request())
            assert replayed is True
            assert failed["status"] == JobStatus.FAILED
            assert "queue unavailable" in failed["error"]
            assert calls == []
            assert manager._futures == {}
            assert manager._cancel_tokens == {}

            retried, replayed = manager.retry(failed["job_id"])
            assert replayed is False
            assert retried["job_id"] != failed["job_id"]
        finally:
            manager.shutdown()
        assert calls == [retried["job_id"]]

    def test_restart_recovers_reserved_run_without_any_job_directory(
        self, tmp_path, monkeypatch
    ):
        calls = []
        manager = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        try:
            reserve = manager._orders.reserve

            def interrupt_before_snapshot(**kwargs):
                reserve(**kwargs)
                raise SystemExit("simulated process interruption")

            monkeypatch.setattr(manager._orders, "reserve", interrupt_before_snapshot)
            with pytest.raises(SystemExit, match="process interruption"):
                manager.submit_production_order(**self._request())
            # A process can die immediately after the transaction, before
            # creating either the directory or status/order compatibility files.
            record = manager._orders.get("atomic-order")
            job_id = record["latest_job_id"]
            persisted = manager._orders.get_run(job_id)
            assert persisted is not None
            assert persisted["status"] == JobStatus.PENDING
            assert not (tmp_path / job_id).exists()
        finally:
            manager.shutdown()

        restarted = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        try:
            failed, _, replayed = restarted.submit_production_order(**self._request())
            assert failed["job_id"] == job_id
            assert failed["status"] == JobStatus.FAILED
            assert replayed is True
            assert calls == []
            retried, _ = restarted.retry(job_id)
        finally:
            restarted.shutdown()
        assert calls == [retried["job_id"]]

    def test_job_directory_failure_still_persists_failed_run(
        self, tmp_path, monkeypatch
    ):
        calls = []
        manager = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        mkdir = Path.mkdir

        def unavailable_directory(path, *args, **kwargs):
            if path.parent == tmp_path and len(path.name) == 12:
                raise PermissionError("run directory unavailable")
            return mkdir(path, *args, **kwargs)

        try:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "mkdir", unavailable_directory)
                with pytest.raises(PermissionError, match="directory unavailable"):
                    manager.submit_production_order(**self._request())
                failed, _, replayed = manager.submit_production_order(**self._request())
                assert replayed is True
                assert failed["status"] == JobStatus.FAILED
                assert manager._orders.get_run(failed["job_id"])["status"] == "failed"
                assert not (tmp_path / failed["job_id"]).exists()
                assert manager._cancel_tokens == {}
        finally:
            manager.shutdown()
        assert calls == []

    def test_legacy_reservation_is_recovered_by_matching_replay_only(
        self, tmp_path
    ):
        request = self._request()
        repository = ProductionOrderRepository(tmp_path)
        repository.reserve(
            order=request["order"],
            job_id="legacy-reserved-run",
            request_fingerprint=repository.request_fingerprint(
                request["order"], config_path=None, shared_defaults_path=None,
                device="cpu", overrides={},
            ),
            idempotency_key=request["idempotency_key"],
        )
        calls = []
        manager = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        try:
            conflicting = {**request, "overrides": {"epochs": 7}}
            with pytest.raises(ValueError, match="different request"):
                manager.submit_production_order(**conflicting)
            assert manager.get("legacy-reserved-run") is None

            # Server-generated order IDs may differ across identical HTTP retries.
            replay_request = {
                **request,
                "order": {**request["order"], "order_id": "new-generated-id"},
            }
            failed, order_id, replayed = manager.submit_production_order(**replay_request)
            assert replayed is True
            assert order_id == "atomic-order"
            assert failed["job_id"] == "legacy-reserved-run"
            assert failed["root_job_id"] == "legacy-reserved-run"
            assert failed["order_id"] == "atomic-order"
            assert failed["status"] == JobStatus.FAILED
            assert failed["config_path"] == ""
            assert "admission interrupted" in failed["error"]
            assert calls == []
            retried, _ = manager.retry(failed["job_id"])
        finally:
            manager.shutdown()
        assert calls == [retried["job_id"]]

    def test_concurrent_replay_dispatches_only_one_run(self, tmp_path):
        calls = []
        manager = JobManager(tmp_path, runner=lambda ctx: calls.append(ctx.job_id))
        try:
            with ThreadPoolExecutor(max_workers=8) as clients:
                results = list(clients.map(
                    lambda _: manager.submit_production_order(**self._request()),
                    range(8),
                ))
            assert sum(not replayed for _, _, replayed in results) == 1
            assert len({info["job_id"] for info, _, _ in results}) == 1
        finally:
            manager.shutdown()
        assert calls == [results[0][0]["job_id"]]


class TestSubmitAndStatus:
    def test_submit_returns_202_and_job_id(self, client, cfg_file):
        r = client.post("/jobs", json={"config_path": str(cfg_file)})
        assert r.status_code == 202
        body = r.json()
        assert body["job_id"]
        # 受理即返回；后台 worker 可能已抢先开跑，故 pending/running 皆可
        assert body["status"] in ("pending", "running")

    def test_job_reaches_succeeded(self, client, cfg_file):
        job_id = client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded"
        assert info["summary"]["r2"] == 0.91
        assert info["started_at"] and info["finished_at"]

    def test_submit_missing_config_400(self, client):
        r = client.post("/jobs", json={"config_path": "/no/such/file.yaml"})
        assert r.status_code == 400

    def test_explicit_job_id_honored(self, client, cfg_file):
        r = client.post(
            "/jobs", json={"config_path": str(cfg_file), "job_id": "myjob01"}
        )
        assert r.json()["job_id"] == "myjob01"

    def test_duplicate_job_id_rejected_without_overwrite(self, client, cfg_file):
        payload = {"config_path": str(cfg_file), "job_id": "stable-job-id"}
        assert client.post("/jobs", json=payload).status_code == 202
        duplicate = client.post("/jobs", json=payload)
        assert duplicate.status_code == 409
        assert "already exists" in duplicate.json()["detail"]

    def test_job_id_rejects_path_traversal(self, client, cfg_file):
        payload = {"config_path": str(cfg_file), "job_id": "../escape"}
        response = client.post("/jobs", json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert response.json()["error"]["location"]["field"] == "job_id"

    def test_unknown_override_rejected_400(self, client, cfg_file):
        r = client.post(
            "/jobs",
            json={"config_path": str(cfg_file), "overrides": {"bogus": 1}},
        )
        assert r.status_code == 400
        assert "bogus" in r.json()["detail"]
        assert r.json()["error"]["code"] == "INVALID_OVERRIDE"
        assert r.json()["error"]["details"]["unknown"] == ["bogus"]

    def test_allowed_override_accepted(self, client, cfg_file):
        r = client.post(
            "/jobs",
            json={"config_path": str(cfg_file), "overrides": {"epochs": 1}},
        )
        assert r.status_code == 202


class TestArtifacts:
    def test_events_returned_after_completion(self, client, cfg_file):
        job_id = client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
        _wait_terminal(client, job_id)
        r = client.get(f"/jobs/{job_id}/events")
        assert r.status_code == 200
        events = r.json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"

    def test_card_returned_after_completion(self, client, cfg_file):
        job_id = client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
        _wait_terminal(client, job_id)
        r = client.get(f"/jobs/{job_id}/card")
        assert r.status_code == 200
        assert r.json()["r2"] == 0.91

    def test_card_404_before_ready(self, client, cfg_file):
        # 未提交任何任务的随机 id → 任务不存在 404
        r = client.get("/jobs/ghost/card")
        assert r.status_code == 404

    def test_model_404_when_not_exported(self, client, cfg_file):
        # fake runner 不产 ONNX → 模型端点应 404（但任务本身存在）
        job_id = client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
        _wait_terminal(client, job_id)
        assert client.get(f"/jobs/{job_id}/model").status_code == 404


class TestListing:
    def test_list_includes_submitted(self, client, cfg_file):
        ids = {
            client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
            for _ in range(3)
        }
        for jid in ids:
            _wait_terminal(client, jid)
        listed = {j["job_id"] for j in client.get("/jobs").json()["jobs"]}
        assert ids <= listed

    def test_get_unknown_job_404(self, client):
        response = client.get("/jobs/nope")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


class TestFailurePath:
    def test_failing_runner_marks_failed(self, tmp_path, cfg_file):
        app = create_app(jobs_dir=tmp_path / "j", runner=_failing_runner, max_workers=1)
        with TestClient(app) as c:
            job_id = c.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
            info = _wait_terminal(c, job_id)
            assert info["status"] == "failed"
            assert "boom" in info["error"]

    @pytest.mark.parametrize("config_path", ["", "   "])
    def test_legacy_job_rejects_empty_config_path(self, client, config_path):
        response = client.post("/jobs", json={"config_path": config_path})

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "CONFIG_NOT_FOUND"


class TestIsolatedRunner:
    def test_process_mode_returns_child_summary(self, tmp_path, cfg_file):
        app = create_app(
            jobs_dir=tmp_path / "process-success",
            runner=_process_success_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=1.0,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            detail = _wait_terminal(client, job_id, timeout=35.0)

            assert detail["status"] == "succeeded"
            assert detail["execution_mode"] == "process"
            assert detail["summary"]["child_pid"] != os.getpid()
            assert client.get(f"/jobs/{job_id}/card").status_code == 200

    def test_process_mode_cooperative_cancel_uses_shared_signal(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "process-cooperative"
        app = create_app(
            jobs_dir=jobs_dir,
            runner=_process_cooperative_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=2.0,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            _wait_path(jobs_dir / job_id / "process-started")

            response = client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "stop isolated runner"},
            )
            assert response.json()["status"] == "canceling"
            detail = _wait_terminal(client, job_id, timeout=5.0)

            assert detail["status"] == "canceled"
            assert detail["cancel_reason"] == "stop isolated runner"
            assert detail["cancel_safe_point"] == "isolated_cooperative_loop"

    def test_process_mode_forces_uncooperative_runner_after_grace(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "process-force-cancel"
        app = create_app(
            jobs_dir=jobs_dir,
            runner=_process_uncooperative_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=0.15,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            _wait_path(jobs_dir / job_id / "process-started")
            client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "hard stop"},
            )
            detail = _wait_terminal(client, job_id, timeout=5.0)

            assert detail["status"] == "canceled"
            assert detail["cancel_safe_point"] == (
                "process_terminated_after_cancel_grace"
            )
            termination = detail["process_termination"]
            assert termination["requested_scope"] == "process_tree"
            assert termination["process_terminated"] is True
            assert termination["tree_termination_succeeded"] is True
            assert detail["artifact_quarantine"]["complete"] is True
            assert not (jobs_dir / job_id / "card.json").exists()
            assert not (jobs_dir / job_id / "onnx").exists()
            assert (
                jobs_dir
                / job_id
                / "_incomplete"
                / "final-artifacts"
                / "card.json"
            ).exists()

    def test_process_mode_hard_timeout_fails_and_quarantines(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "process-timeout"
        app = create_app(
            jobs_dir=jobs_dir,
            runner=_process_uncooperative_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=1.0,
            # Windows/Python 3.8 spawn may spend several seconds importing
            # Torch before the test runner writes its start marker. Keep the
            # deadline above startup cost while still exercising hard timeout.
            run_timeout_seconds=20.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            _wait_path(jobs_dir / job_id / "process-started")
            detail = _wait_terminal(client, job_id, timeout=26.0)

            assert detail["status"] == "failed"
            assert "IsolatedRunnerTimeoutError" in detail["error"]
            assert detail["artifact_quarantine"]["safe_point"] == (
                "process_run_timeout"
            )
            assert detail["process_termination"]["reason"] == "run_timeout"
            assert detail["process_termination"]["process_terminated"] is True
            assert not (jobs_dir / job_id / "card.json").exists()
            assert client.get(f"/jobs/{job_id}/card").status_code == 409

    def test_process_mode_terminates_grandchild_process_tree(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "process-tree"
        app = create_app(
            jobs_dir=jobs_dir,
            runner=_process_tree_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=0.15,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            heartbeat = jobs_dir / job_id / "grandchild-heartbeat"
            _wait_path(heartbeat)
            client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "stop process tree"},
            )
            detail = _wait_terminal(client, job_id, timeout=5.0)

            assert detail["status"] == "canceled"
            termination = detail["process_termination"]
            assert termination["requested_scope"] == "process_tree"
            assert termination["attempted_backend"] in {
                "windows_job_object",
                "windows_taskkill",
                "posix_process_group",
            }
            assert termination["tree_termination_succeeded"] is True
            time.sleep(0.2)
            stopped_value = heartbeat.read_text(encoding="utf-8")
            time.sleep(0.35)
            assert heartbeat.read_text(encoding="utf-8") == stopped_value

    def test_process_tree_failure_falls_back_to_direct_process(
        self, tmp_path, cfg_file, monkeypatch
    ):
        jobs_dir = tmp_path / "process-tree-fallback"
        app = create_app(
            jobs_dir=jobs_dir,
            runner=_process_uncooperative_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=0.15,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            _wait_path(jobs_dir / job_id / "process-started")

            if os.name == "nt":
                monkeypatch.setattr(
                    JobManager,
                    "_terminate_windows_job",
                    staticmethod(
                        lambda _handle: (
                            False,
                            "simulated process-tree failure",
                        )
                    ),
                )
            elif os.name == "posix":
                def fail_tree_termination(*_args, **_kwargs):
                    raise OSError("simulated process-tree failure")

                monkeypatch.setattr(
                    "dsnnml.service.job_manager.os.killpg",
                    fail_tree_termination,
                )
            else:
                pytest.skip("no process-tree backend on this platform")

            client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "exercise fallback"},
            )
            detail = _wait_terminal(client, job_id, timeout=5.0)

            termination = detail["process_termination"]
            assert detail["status"] == "canceled"
            assert termination["backend"] == "direct_process"
            assert termination["tree_termination_succeeded"] is False
            assert termination["process_terminated"] is True
            assert "simulated process-tree failure" in termination["error"]

    def test_process_mode_child_failure_is_reported(self, tmp_path, cfg_file):
        app = create_app(
            jobs_dir=tmp_path / "process-failure",
            runner=_failing_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=1.0,
            run_timeout_seconds=30.0,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            detail = _wait_terminal(client, job_id, timeout=35.0)

            assert detail["status"] == "failed"
            assert "IsolatedRunnerError" in detail["error"]
            assert "RuntimeError: boom" in detail["error"]
            assert detail["artifact_quarantine"]["safe_point"] == (
                "isolated_runner_failure"
            )

    def test_process_mode_shutdown_cancels_active_child(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "process-shutdown"
        manager = JobManager(
            jobs_dir=jobs_dir,
            runner=_process_uncooperative_runner,
            max_workers=1,
            execution_mode="process",
            cancel_grace_seconds=0.15,
            run_timeout_seconds=None,
        )
        job = manager.submit(config_path=str(cfg_file))
        _wait_path(jobs_dir / job["job_id"] / "process-started")

        started = time.monotonic()
        manager.shutdown(wait=True)
        elapsed = time.monotonic() - started
        detail = manager.get(job["job_id"])

        assert elapsed < 5.0
        assert detail["status"] == "canceled"
        assert detail["cancel_reason"] == "service shutdown"
        assert detail["cancel_safe_point"] == (
            "process_terminated_after_cancel_grace"
        )


class TestFailureRetry:
    def test_failed_job_retry_creates_new_run_with_lineage(
        self, tmp_path, cfg_file
    ):
        calls = {"count": 0}

        def fail_once(ctx):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("transient")
            return _fake_runner(ctx)

        app = create_app(
            jobs_dir=tmp_path / "retry-jobs",
            runner=fail_once,
            max_workers=1,
        )
        with TestClient(app) as c:
            source_id = c.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert _wait_terminal(c, source_id)["status"] == "failed"

            response = c.post(
                f"/jobs/{source_id}/retry",
                json={
                    "idempotency_key": "retry-once",
                    "reason": "transient worker failure",
                },
            )
            assert response.status_code == 202
            retry_ref = response.json()
            assert retry_ref["job_id"] != source_id
            assert retry_ref["source_job_id"] == source_id
            assert retry_ref["root_job_id"] == source_id
            assert retry_ref["attempt"] == 2
            assert retry_ref["idempotent_replay"] is False

            retried = _wait_terminal(c, retry_ref["job_id"])
            assert retried["status"] == "succeeded"
            assert retried["retry_reason"] == "transient worker failure"
            assert retried["config_path"] == str(cfg_file)

    def test_retry_imports_verified_source_stage_into_new_run(
        self, tmp_path, cfg_file
    ):
        runner = _LineageRetryRunner()
        jobs_dir = tmp_path / "lineage-retry"
        app = create_app(jobs_dir=jobs_dir, runner=runner, max_workers=1)
        with TestClient(app) as c:
            source_id = c.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert _wait_terminal(c, source_id)["status"] == "failed"

            retry_ref = c.post(
                f"/jobs/{source_id}/retry",
                json={"idempotency_key": "reuse-source-stage"},
            ).json()
            retried = _wait_terminal(c, retry_ref["job_id"])

            assert retried["status"] == "succeeded"
            assert retried["summary"]["cache_hit"] is True
            assert retried["summary"]["resume_source_job_id"] == source_id
            assert Path(
                retried["summary"]["resume_source_dir"]
            ).resolve() == (jobs_dir / source_id).resolve()
            assert runner.node_calls == 1
            stages = c.get(
                f"/jobs/{retry_ref['job_id']}/stages"
            ).json()
            assert stages[0]["cache_origin"]["source_job_id"] == source_id
            imported = Path(stages[0]["artifacts"]["checkpoint"]).resolve()
            imported.relative_to(
                (jobs_dir / retry_ref["job_id"]).resolve()
            )

    def test_retry_idempotency_survives_service_restart(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "retry-restart"
        app = create_app(jobs_dir=jobs_dir, runner=_failing_runner, max_workers=1)
        with TestClient(app) as c:
            source_id = c.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            _wait_terminal(c, source_id)
            first = c.post(
                f"/jobs/{source_id}/retry",
                json={"idempotency_key": "stable-retry"},
            )
            assert first.status_code == 202
            retry_id = first.json()["job_id"]
            _wait_terminal(c, retry_id)

        restarted = create_app(
            jobs_dir=jobs_dir,
            runner=_failing_runner,
            max_workers=1,
        )
        with TestClient(restarted) as c:
            replay = c.post(
                f"/jobs/{source_id}/retry",
                json={"idempotency_key": "stable-retry"},
            )
            assert replay.status_code == 202
            assert replay.json()["job_id"] == retry_id
            assert replay.json()["idempotent_replay"] is True

    def test_concurrent_retry_with_same_key_creates_one_run(
        self, tmp_path, cfg_file
    ):
        manager = JobManager(
            jobs_dir=tmp_path / "retry-concurrent",
            runner=_failing_runner,
            max_workers=1,
        )
        try:
            source_id = manager.submit(config_path=str(cfg_file))["job_id"]
            end = time.monotonic() + 5
            while manager.get(source_id)["status"] != JobStatus.FAILED:
                if time.monotonic() >= end:
                    raise AssertionError("source job did not fail")
                time.sleep(0.02)

            with ThreadPoolExecutor(max_workers=4) as callers:
                results = list(
                    callers.map(
                        lambda _: manager.retry(
                            source_id,
                            idempotency_key="concurrent-retry",
                        ),
                        range(4),
                    )
                )

            assert len({info["job_id"] for info, _ in results}) == 1
            assert [replayed for _, replayed in results].count(False) == 1
            assert [replayed for _, replayed in results].count(True) == 3
        finally:
            manager.shutdown()

    def test_production_order_retry_is_added_to_same_order(
        self, tmp_path, cfg_file
    ):
        calls = {"count": 0}

        def fail_once(ctx):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("transient")
            return _fake_runner(ctx)

        app = create_app(
            jobs_dir=tmp_path / "order-retry",
            runner=fail_once,
            max_workers=1,
        )
        with TestClient(app) as c:
            payload = TestModelGraphContract._production_order_payload(cfg_file)
            order_ref = c.post("/production-orders", json=payload).json()
            _wait_terminal(c, order_ref["job_id"])
            retry_ref = c.post(
                f"/jobs/{order_ref['job_id']}/retry",
                json={"idempotency_key": "order-retry"},
            ).json()
            _wait_terminal(c, retry_ref["job_id"])

            order = c.get(
                f"/production-orders/{order_ref['order_id']}"
            ).json()
            assert [item["job_id"] for item in order["jobs"]] == [
                order_ref["job_id"],
                retry_ref["job_id"],
            ]
            assert order["job"]["job_id"] == retry_ref["job_id"]

    def test_graph_native_order_retry_keeps_config_path_empty(self, tmp_path):
        calls = {"count": 0}

        def fail_once(ctx):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("transient")
            return _fake_runner(ctx)

        snapshots = tmp_path / "snapshots.parquet"
        snapshots.write_bytes(b"placeholder")
        payload = {
            "name": "Graph-native POD order",
            "recipe_snapshot": {
                "graph_id": "native-pod",
                "name": "Native POD",
                "nodes": [
                    {
                        "node_id": "reducer",
                        "component": "PODReducer",
                        "kind": "reduction",
                        "input_ports": ["snapshots"],
                    }
                ],
                "output_node": "reducer",
            },
            "data_bindings": {
                "reducer.snapshots": {
                    "artifact_id": "snapshots-v1",
                    "uri": snapshots.as_uri(),
                    "kind": "dataset",
                    "format": "parquet",
                }
            },
        }
        app = create_app(
            jobs_dir=tmp_path / "native-order-retry",
            runner=fail_once,
            max_workers=1,
        )
        with TestClient(app) as client:
            created = client.post("/production-orders", json=payload)
            assert created.status_code == 202, created.text
            source_id = created.json()["job_id"]
            source = _wait_terminal(client, source_id)
            assert source["status"] == "failed"
            assert source["config_path"] == ""
            assert source["shared_defaults_path"] == ""

            retried = client.post(
                f"/jobs/{source_id}/retry",
                json={"idempotency_key": "native-retry"},
            )
            assert retried.status_code == 202, retried.text
            retry_info = _wait_terminal(
                client,
                retried.json()["job_id"],
            )
            assert retry_info["status"] == "succeeded"
            assert retry_info["config_path"] == ""
            assert retry_info["shared_defaults_path"] == ""

    def test_non_failed_job_is_not_retryable(self, client, cfg_file):
        source_id = client.post(
            "/jobs", json={"config_path": str(cfg_file)}
        ).json()["job_id"]
        assert _wait_terminal(client, source_id)["status"] == "succeeded"

        response = client.post(f"/jobs/{source_id}/retry", json={})

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "JOB_NOT_RETRYABLE"

    def test_retry_unknown_job_returns_structured_404(self, client):
        response = client.post("/jobs/missing/retry", json={})

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


class TestJobCancellation:
    def test_cancel_during_acceptance_cannot_be_overwritten_by_success(
        self, tmp_path, cfg_file, monkeypatch
    ):
        jobs_dir = tmp_path / "cancel-during-acceptance"
        acceptance_ready = threading.Event()
        release_acceptance = threading.Event()
        apply_acceptance = JobManager._apply_acceptance

        def pause_after_acceptance(manager, **kwargs):
            result = apply_acceptance(manager, **kwargs)
            acceptance_ready.set()
            if not release_acceptance.wait(timeout=5):
                raise RuntimeError("acceptance test timed out")
            return result

        monkeypatch.setattr(
            JobManager, "_apply_acceptance", pause_after_acceptance
        )
        app = create_app(jobs_dir=jobs_dir, runner=_fake_runner)
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            try:
                assert acceptance_ready.wait(timeout=5)
                response = client.post(
                    f"/jobs/{job_id}/cancel",
                    json={"reason": "stop before completion"},
                )
                assert response.status_code == 200
                assert response.json()["status"] == "canceling"
            finally:
                release_acceptance.set()

            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "canceled"
            assert detail["cancel_reason"] == "stop before completion"
            assert detail["cancel_safe_point"] == "acceptance_complete"
            assert detail["summary"] == {}
            assert detail["artifact_quarantine"]["complete"] is True
            assert client.get(f"/jobs/{job_id}/card").status_code == 409
            assert not (jobs_dir / job_id / "card.json").exists()
            assert (
                jobs_dir / job_id / "_incomplete" / "final-artifacts" / "card.json"
            ).is_file()
            assert client.get(f"/jobs/{job_id}/events").json()[-1]["event"] == (
                "run_canceled"
            )

        restarted = JobManager(jobs_dir=jobs_dir, runner=_fake_runner)
        try:
            assert restarted.get(job_id)["status"] == JobStatus.CANCELED
        finally:
            restarted.shutdown()

    def test_pending_order_run_is_canceled_atomically_and_persists(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "cancel-jobs"
        runner = _BlockingRunner()
        app = create_app(jobs_dir=jobs_dir, runner=runner, max_workers=1)
        canceled_id = ""
        with TestClient(app) as client:
            first_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert runner.started.wait(timeout=2)

            payload = TestModelGraphContract._production_order_payload(cfg_file)
            order_ref = client.post("/production-orders", json=payload).json()
            canceled_id = order_ref["job_id"]
            assert client.get(f"/jobs/{canceled_id}").json()["status"] == "pending"

            response = client.post(
                f"/jobs/{canceled_id}/cancel",
                json={"reason": "operator withdrew queued run"},
            )
            assert response.status_code == 200
            assert response.json() == {
                "job_id": canceled_id,
                "status": "canceled",
                "cancel_reason": "operator withdrew queued run",
            }
            detail = client.get(f"/jobs/{canceled_id}").json()
            assert detail["status"] == "canceled"
            assert detail["started_at"] is None
            assert detail["finished_at"]
            assert detail["cancel_reason"] == "operator withdrew queued run"

            order = client.get(
                f"/production-orders/{order_ref['order_id']}"
            ).json()
            assert order["job"]["job_id"] == canceled_id
            assert order["job"]["status"] == "canceled"

            stream = client.get(f"/jobs/{canceled_id}/logs")
            assert stream.status_code == 200
            assert '"status": "canceled"' in stream.text

            running_cancel = client.post(
                f"/jobs/{first_id}/cancel", json={}
            )
            assert running_cancel.status_code == 200
            assert running_cancel.json()["status"] == "canceling"
            assert client.get("/health").json()["active_jobs"] == 1
            runner.release.set()
            first = _wait_terminal(client, first_id)
            assert first["status"] == "canceled"
            assert first["cancel_safe_point"] == "runner_complete"

        assert runner.calls == [first_id]
        restarted = JobManager(jobs_dir=jobs_dir, runner=lambda ctx: {})
        try:
            assert restarted.get(canceled_id)["status"] == JobStatus.CANCELED
        finally:
            restarted.shutdown()

    def test_cancel_unknown_job_returns_structured_404(self, client):
        response = client.post("/jobs/missing/cancel", json={})

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "JOB_NOT_FOUND"

    def test_running_job_stops_at_cooperative_safe_point(
        self, tmp_path, cfg_file
    ):
        runner = _CooperativeRunner()
        app = create_app(
            jobs_dir=tmp_path / "cooperative-cancel",
            runner=runner,
            max_workers=1,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert runner.started.wait(timeout=2)

            response = client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "stop active training"},
            )
            assert response.status_code == 200
            assert response.json()["status"] == "canceling"

            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "canceled"
            assert detail["cancel_reason"] == "stop active training"
            assert detail["cancel_safe_point"] == "cooperative_test_loop"
            assert detail["error"] is None
            events = client.get(f"/jobs/{job_id}/events").json()
            assert events[-1]["event"] == "run_canceled"
            assert events[-1]["safe_point"] == "cooperative_test_loop"

            repeated = client.post(f"/jobs/{job_id}/cancel", json={})
            assert repeated.status_code == 409
            assert repeated.json()["error"]["code"] == "JOB_NOT_CANCELABLE"

    def test_canceled_run_quarantines_final_artifacts_but_keeps_checkpoint(
        self, tmp_path, cfg_file
    ):
        jobs_dir = tmp_path / "artifact-quarantine"
        runner = _ArtifactBlockingRunner()
        app = create_app(jobs_dir=jobs_dir, runner=runner, max_workers=1)
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert runner.started.wait(timeout=2)

            cancel = client.post(
                f"/jobs/{job_id}/cancel",
                json={"reason": "withdraw partial delivery"},
            )
            assert cancel.json()["status"] == "canceling"
            blocked_card = client.get(f"/jobs/{job_id}/card")
            blocked_model = client.get(f"/jobs/{job_id}/model")
            assert blocked_card.status_code == 409
            assert blocked_model.status_code == 409
            assert (
                blocked_card.json()["error"]["code"]
                == "JOB_ARTIFACTS_UNAVAILABLE"
            )

            runner.release.set()
            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "canceled"
            quarantine = detail["artifact_quarantine"]
            assert quarantine["complete"] is True
            assert {
                entry["source"] for entry in quarantine["entries"]
            } == {
                "card.json",
                "onnx",
                "primary/card.json",
                "auxiliary/card.json",
                "auxiliary/onnx",
            }

            job_dir = jobs_dir / job_id
            assert not (job_dir / "card.json").exists()
            assert not (job_dir / "onnx").exists()
            assert not (job_dir / "primary" / "card.json").exists()
            assert not (job_dir / "auxiliary" / "card.json").exists()
            assert (job_dir / "checkpoints" / "best.pt").exists()
            assert (
                job_dir
                / "_incomplete"
                / "final-artifacts"
                / "onnx"
                / "blackbox_step.onnx"
            ).exists()
            assert (
                job_dir / "_incomplete" / "artifact-quarantine.json"
            ).exists()

            assert client.get(f"/jobs/{job_id}/card").status_code == 409
            assert client.get(f"/jobs/{job_id}/model").status_code == 409

        restarted = JobManager(jobs_dir=jobs_dir, runner=lambda ctx: {})
        try:
            restored = restarted.get(job_id)
            assert restored["status"] == JobStatus.CANCELED
            assert restored["artifact_quarantine"]["complete"] is True
            assert not restarted.card_path(job_id).exists()
            assert not restarted.model_path(job_id).exists()
        finally:
            restarted.shutdown()

    def test_quarantine_manifest_failure_still_reaches_terminal_state(
        self, tmp_path, cfg_file, monkeypatch
    ):
        jobs_dir = tmp_path / "manifest-failure"
        runner = _ArtifactBlockingRunner()
        app = create_app(jobs_dir=jobs_dir, runner=runner, max_workers=1)

        def fail_manifest_write(_root, _record):
            raise OSError("simulated quarantine manifest failure")

        monkeypatch.setattr(
            app.state.manager,
            "_write_quarantine_manifest",
            fail_manifest_write,
        )
        with TestClient(app) as client:
            job_id = client.post(
                "/jobs", json={"config_path": str(cfg_file)}
            ).json()["job_id"]
            assert runner.started.wait(timeout=2)
            assert (
                client.post(f"/jobs/{job_id}/cancel", json={}).json()["status"]
                == "canceling"
            )
            runner.release.set()

            detail = _wait_terminal(client, job_id)
            assert detail["status"] == "canceled"
            assert detail["artifact_quarantine"]["complete"] is False
            assert "simulated quarantine manifest failure" in (
                detail["artifact_quarantine"]["manifest_error"]
            )
            assert not (
                jobs_dir / job_id / "_incomplete" / "artifact-quarantine.json"
            ).exists()
            assert client.get(f"/jobs/{job_id}/card").status_code == 409
            assert client.get(f"/jobs/{job_id}/model").status_code == 409


class TestOrphanRecovery:
    def _seed_status(self, jobs_dir, job_id, status):
        d = jobs_dir / job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(
            json.dumps({"job_id": job_id, "status": status, "summary": {}}),
            encoding="utf-8",
        )

    def test_running_job_marked_failed_on_restart(self, tmp_path):
        jobs_dir = tmp_path / "jobs"
        self._seed_status(jobs_dir, "stuck01", JobStatus.RUNNING)
        self._seed_status(jobs_dir, "pend01", JobStatus.PENDING)
        self._seed_status(jobs_dir, "canceling01", JobStatus.CANCELING)
        canceling_card = jobs_dir / "canceling01" / "card.json"
        canceling_card.write_text('{"partial": true}', encoding="utf-8")
        # 新进程拉起 JobManager → 应把残留运行中任务判为 failed
        mgr = JobManager(jobs_dir=jobs_dir, runner=lambda ctx: {})
        assert mgr.get("stuck01")["status"] == JobStatus.FAILED
        assert "中断" in mgr.get("stuck01")["error"]
        assert mgr.get("pend01")["status"] == JobStatus.FAILED
        assert mgr.get("canceling01")["status"] == JobStatus.FAILED
        assert not canceling_card.exists()
        assert (
            jobs_dir
            / "canceling01"
            / "_incomplete"
            / "final-artifacts"
            / "card.json"
        ).exists()

    def test_terminal_jobs_untouched_on_restart(self, tmp_path):
        jobs_dir = tmp_path / "jobs"
        self._seed_status(jobs_dir, "done01", JobStatus.SUCCEEDED)
        mgr = JobManager(jobs_dir=jobs_dir, runner=lambda ctx: {})
        assert mgr.get("done01")["status"] == JobStatus.SUCCEEDED

    def test_manifest_failure_does_not_block_orphan_recovery(
        self, tmp_path, monkeypatch
    ):
        jobs_dir = tmp_path / "jobs"
        self._seed_status(jobs_dir, "canceling01", JobStatus.CANCELING)

        def fail_manifest_write(_root, _record):
            raise OSError("simulated restart manifest failure")

        monkeypatch.setattr(
            JobManager,
            "_write_quarantine_manifest",
            staticmethod(fail_manifest_write),
        )
        mgr = JobManager(jobs_dir=jobs_dir, runner=lambda ctx: {})
        try:
            recovered = mgr.get("canceling01")
            assert recovered["status"] == JobStatus.FAILED
            assert recovered["artifact_quarantine"]["complete"] is False
            assert "simulated restart manifest failure" in (
                recovered["artifact_quarantine"]["manifest_error"]
            )
        finally:
            mgr.shutdown()

    def test_production_orders_survive_service_restart(self, tmp_path, cfg_file):
        jobs_dir = tmp_path / "jobs"
        app = create_app(jobs_dir=jobs_dir, runner=_fake_runner, max_workers=1)
        with TestClient(app) as client:
            payload = TestModelGraphContract._production_order_payload(cfg_file)
            ref = client.post("/production-orders", json=payload).json()
            _wait_terminal(client, ref["job_id"])

        restarted = create_app(
            jobs_dir=jobs_dir,
            runner=_fake_runner,
            max_workers=1,
        )
        with TestClient(restarted) as client:
            detail = client.get(f"/production-orders/{ref['order_id']}")
            assert detail.status_code == 200
            assert detail.json()["job"]["job_id"] == ref["job_id"]
            listed = client.get("/production-orders").json()["orders"]
            assert [item["order"]["order_id"] for item in listed] == [
                ref["order_id"]
            ]


class TestSSE:
    def test_logs_stream_ends(self, client, cfg_file):
        job_id = client.post("/jobs", json={"config_path": str(cfg_file)}).json()["job_id"]
        _wait_terminal(client, job_id)
        with client.stream("GET", f"/jobs/{job_id}/logs") as resp:
            assert resp.status_code == 200
            payload = "".join(resp.iter_text())
        assert "run_start" in payload
        assert "stream_end" in payload
