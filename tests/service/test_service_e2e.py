# tests/service/test_service_e2e.py
"""真实 DefaultJobRunner 端到端测试（经 HTTP 服务，不用 fake）。

用合成 Parquet + overrides 压到最小规模（seq_len=16/epochs=2/不简化），真正走通
service → DefaultJobRunner → ConfigParser → builder → ParquetLoader → Trainer →
TrainingLogger → ModelReportGenerator → ONNX 导出，并验证三件产物经 API 可取：
events / card / model.onnx。

这是 fake-runner 集成测试（test_service.py）覆盖不到的「引擎真的能跑」证据，
单独成文件且较慢（CPU 上数十秒），按需运行：pytest tests/service/test_service_e2e.py
"""

import json
import time
import zipfile
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.stage_manifest import StageManifestStore

_ROOT = Path(__file__).parent.parent.parent
_CONFIG = _ROOT / "configs" / "subjects" / "aero_performance.yaml"
_DIST_CONFIG = _ROOT / "configs" / "subjects" / "distortion.yaml"


@pytest.fixture(scope="module")
def synth_parquet(tmp_path_factory):
    """造一段连续轨迹合成 Parquet（复用里程碑4 脚本的生成器）。"""
    from scripts.train_from_parquet import _synth_parquet

    d = tmp_path_factory.mktemp("e2e_data")
    return _synth_parquet(d / "run_0001.parquet", rows=3000)


def _wait_terminal(client, job_id, timeout=180.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        info = client.get(f"/jobs/{job_id}").json()
        if info["status"] in ("succeeded", "failed"):
            return info
        time.sleep(0.2)
    raise AssertionError(f"任务未在 {timeout}s 内进入终态")


@pytest.fixture
def reduction_snapshots(tmp_path):
    import numpy as np
    import pandas as pd

    t = np.arange(80, dtype=np.float32)
    phase = 2.0 * np.pi * t / 20.0
    frame = pd.DataFrame(
        {
            "time": t,
            "mode_cos": np.cos(phase),
            "mode_sin": np.sin(phase),
            "coupled": 0.6 * np.cos(phase) - 0.2 * np.sin(phase),
        }
    )
    path = tmp_path / "snapshots.parquet"
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def stable_lti_npz(tmp_path):
    import numpy as np

    rng = np.random.default_rng(17)
    matrix = rng.standard_normal((12, 12))
    A = -(matrix @ matrix.T) - np.eye(12)
    B = rng.standard_normal((12, 1))
    C = rng.standard_normal((2, 12))
    D = np.zeros((2, 1))
    path = tmp_path / "stable_lti.npz"
    np.savez(path, A=A, B=B, C=C, D=D)
    return path


@pytest.fixture
def staged_field_npz(tmp_path):
    import numpy as np

    from dsnnml.training.distortion_data import synth_cond_field

    conditions, fields = synth_cond_field(
        80,
        n_rings=2,
        n_sectors=4,
        deviation=True,
        seed=23,
    )
    path = tmp_path / "staged_field.npz"
    np.savez(
        path,
        conditions=conditions.numpy(),
        fields=fields.numpy(),
    )
    return path


@pytest.fixture
def temporal_field_npz(tmp_path):
    import numpy as np

    coarse_axis = np.linspace(0.0, 1.0, 3, dtype=np.float32)
    dense_axis = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    cx, cy = np.meshgrid(coarse_axis, coarse_axis, indexing="ij")
    dx, dy = np.meshgrid(dense_axis, dense_axis, indexing="ij")
    coarse_coords = np.stack([cx.reshape(-1), cy.reshape(-1)], axis=1)
    dense_coords = np.stack([dx.reshape(-1), dy.reshape(-1)], axis=1)

    def basis(coords):
        x, y = coords[:, 0], coords[:, 1]
        return np.stack(
            [
                np.ones_like(x),
                np.sin(np.pi * x) * np.cos(np.pi * y),
                x - y,
            ],
            axis=0,
        )

    t = np.arange(72, dtype=np.float32)
    conditions = np.stack(
        [
            np.sin(t / 7.0),
            np.cos(t / 11.0),
            t / float(t[-1]),
        ],
        axis=1,
    )
    coefficients = np.stack(
        [
            0.4 * conditions[:, 0] + 0.2 * conditions[:, 2],
            -0.3 * conditions[:, 1] + 0.1 * conditions[:, 0],
            0.2 * conditions[:, 0] - 0.15 * conditions[:, 1],
        ],
        axis=1,
    )
    coarse_fields = coefficients @ basis(coarse_coords)
    dense_fields = coefficients @ basis(dense_coords)
    path = tmp_path / "temporal_field.npz"
    np.savez(
        path,
        conditions=conditions,
        coarse_fields=coarse_fields,
        dense_fields=dense_fields,
        coarse_coords=coarse_coords,
        dense_coords=dense_coords,
    )
    return path


def test_pod_lstm_rbf_field_surrogate_production_order(
    tmp_path,
    temporal_field_npz,
):
    import onnx

    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "field_surrogate_pod_lstm_rbf.yaml").read_text(
            encoding="utf-8"
        )
    )
    recipe["nodes"][0]["parameters"].update(
        {
            "n_modes": 3,
            "hidden_dims": [12],
            "seq_len": 4,
            "epochs": 3,
            "batch_size": 8,
            "dropout": 0.0,
        }
    )
    request = {
        "name": "POD LSTM RBF field surrogate",
        "recipe_snapshot": recipe,
        "requested_delivery_format": "onnx",
        "data_bindings": {
            "surrogate.training_data": {
                "artifact_id": "temporal-field-v1",
                "uri": str(temporal_field_npz),
                "kind": "dataset",
                "format": "npz",
                "version": "v1",
            }
        },
        "acceptance_criteria": {},
        "overrides": {
            "epochs": 2,
            "export_onnx": True,
            "fmu_check": False,
        },
    }
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        response_body = response.json()
        assert response_body["delivery_capability"]["downloadable_formats"] == ["onnx"]
        job_id = response_body["job_id"]
        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")
        assert info["config_path"] == ""
        assert info["shared_defaults_path"] == ""

        summary = info["summary"]
        assert summary["execution_shape"] == "field_surrogate"
        assert summary["component"] == "FieldSurrogate"
        assert summary["delivery_type"] == "realtime_model"
        assert summary["internal_components"] == [
            "PODReducer",
            "LSTMBlackbox",
            "RBFLifter",
        ]
        assert summary["delivery_capability"]["requested_format"] == "onnx"
        assert summary["delivery_capability"]["available_formats"] == ["onnx"]
        assert summary["delivery_capability"]["planned_formats"] == ["fmu"]
        assert all(key in summary for key in ("r2", "rmse", "relative_l2", "onnx_step_model"))

        events = client.get(f"/jobs/{job_id}/events").json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"
        assert all(event["node_id"] == "surrogate" for event in events)
        assert len([event for event in events if event["event"] == "epoch"]) == 2

        stages = client.get(f"/jobs/{job_id}/stages").json()
        assert len(stages) == 1
        assert stages[0]["component"] == "FieldSurrogate"
        assert stages[0]["status"] == "succeeded"
        assert stages[0]["cache_reusable"] is True
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert "workspace_uri" not in stages[0]["execution_runtime"]

        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["architecture"] == "FieldSurrogate"
        assert card["extra"]["delivery_type"] == "realtime_model"
        assert card["training"]["split"]["strategy"] == ("temporal_before_windowing")
        assert len(card["training"]["history"]) == 2
        assert card["model_contract"]["output_asset_count"] == 1
        assert card["model_contract"]["delivery_capability"]["primary_artifact_ready"] is True

        model_response = client.get(f"/jobs/{job_id}/model")
        assert model_response.status_code == 200
        onnx.checker.check_model(onnx.load_from_string(model_response.content))


def test_pod_lstm_rbf_rejects_incomplete_npz(tmp_path):
    import numpy as np

    invalid_path = tmp_path / "incomplete_field.npz"
    np.savez(
        invalid_path,
        conditions=np.zeros((24, 2), dtype=np.float32),
    )
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "field_surrogate_pod_lstm_rbf.yaml").read_text(
            encoding="utf-8"
        )
    )
    recipe["nodes"][0]["parameters"].update({"seq_len": 2, "epochs": 1})
    request = {
        "name": "Invalid field surrogate data",
        "recipe_snapshot": recipe,
        "data_bindings": {
            "surrogate.training_data": {
                "artifact_id": "invalid-field-v1",
                "uri": str(invalid_path),
                "format": "npz",
            }
        },
        "overrides": {"export_onnx": False},
    }
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202
        info = _wait_terminal(client, response.json()["job_id"])
        assert info["status"] == "failed"
        assert "FieldSurrogate NPZ is missing arrays" in info["error"]
        assert client.get(f"/jobs/{response.json()['job_id']}/model").status_code == 409


def test_field_surrogate_resumes_and_rejects_tampered_checkpoint(
    tmp_path,
    temporal_field_npz,
    monkeypatch,
):
    import json

    import torch

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.cancellation import (
        CancellationRequested,
        CancellationToken,
    )
    from dsnnml.service.field_surrogate_execution import (
        execute_field_surrogate,
    )
    from dsnnml.service.node_runner import (
        NodeExecutionContext,
        NodeExecutionEnvelope,
        NodeRuntimeResources,
    )
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    parameters = {
        "n_modes": 3,
        "hidden_dims": [12],
        "seq_len": 4,
        "epochs": 3,
        "batch_size": 8,
        "dropout": 0.0,
    }
    artifact = ArtifactRef(
        artifact_id="temporal-field-v1",
        uri=str(temporal_field_npz),
        kind="dataset",
        format="npz",
        version="v1",
    )
    fingerprint = "f" * 64

    def job_workspace(job_id):
        job_dir = tmp_path / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def node_context(job_dir, *, source_job_id="", cancellation_token=None):
        return NodeExecutionContext(
            component="FieldSurrogate",
            node_id="surrogate",
            stage_id="stage-1",
            inputs={"training_data": artifact},
            execution_fingerprint=fingerprint,
            envelope=NodeExecutionEnvelope(
                graph_id="field-surrogate-resume",
                component="FieldSurrogate",
                node_id="surrogate",
                stage_id="stage-1",
                input_ports=("training_data",),
                inputs={"training_data": artifact},
                parameters=parameters,
                execution_fingerprint=fingerprint,
            ),
            runtime=NodeRuntimeResources.from_local_workspace(
                job_dir.name,
                job_dir,
                metadata={
                    "overrides": {"epochs": 3, "export_onnx": False},
                    "model_path": "onnx/field_surrogate_step.onnx",
                    "resume_source_run_id": source_job_id,
                },
            ),
            cancellation_token=cancellation_token,
        )

    token = CancellationToken()
    original_save = RunCheckpointStore.save

    def save_then_cancel(store, payload, *, completed_epoch):
        result = original_save(
            store,
            payload,
            completed_epoch=completed_epoch,
        )
        if store.root.parents[1].name == "source":
            token.request("simulate failure after epoch checkpoint")
        return result

    monkeypatch.setattr(RunCheckpointStore, "save", save_then_cancel)
    source = job_workspace("source")
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(node_context(source, cancellation_token=token))

    source_resume = source / "checkpoints" / "in_progress"
    manifest_path = next(source_resume.glob("*-resume.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["completed_epoch"] == 1

    resumed = job_workspace("resumed")
    resumed_result = execute_field_surrogate(
        node_context(
            resumed,
            source_job_id="source",
        )
    )
    resumed_summary = resumed_result.outputs["summary"]
    assert resumed_summary["resumed_from_epoch"] == 1
    assert resumed_summary["resume_status"] == "restored"
    assert resumed_summary["resume_source_job_id"] == "source"
    assert len(resumed_summary["stage_results"]) == 1
    resumed_events = [
        json.loads(line) for line in (resumed / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert resumed_events[0]["resumed_from_epoch"] == 1
    assert [event["epoch"] for event in resumed_events if event["event"] == "epoch"] == [2, 3]
    resumed_card = json.loads((resumed / "card.json").read_text(encoding="utf-8"))
    assert resumed_card["training"]["resume_status"] == "restored"
    assert not any((resumed / "checkpoints" / "in_progress").glob("*-resume.json"))

    generation = source_resume / manifest["checkpoint_file"]
    generation.write_bytes(generation.read_bytes() + b"tampered")
    fallback = job_workspace("fallback")
    fallback_result = execute_field_surrogate(
        node_context(
            fallback,
            source_job_id="source",
        )
    )
    fallback_summary = fallback_result.outputs["summary"]
    assert fallback_summary["resumed_from_epoch"] == 0
    assert fallback_summary["resume_status"] == "checkpoint_size_mismatch"
    assert fallback_summary["resume_source_job_id"] == ""
    fallback_events = [
        json.loads(line) for line in (fallback / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["epoch"] for event in fallback_events if event["event"] == "epoch"] == [1, 2, 3]
    resumed_checkpoint = torch.load(
        resumed_result.artifacts["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )
    fallback_checkpoint = torch.load(
        fallback_result.artifacts["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )
    for name, value in resumed_checkpoint["state_dict"].items():
        assert torch.equal(value, fallback_checkpoint["state_dict"][name])


@pytest.mark.parametrize(
    ("recipe_name", "component"),
    [
        ("reduction_pod.yaml", "PODReducer"),
        ("reduction_dmd.yaml", "DMDReducer"),
    ],
)
def test_standalone_reduction_production_order(
    tmp_path,
    reduction_snapshots,
    recipe_name,
    component,
):
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / recipe_name).read_text(encoding="utf-8")
    )
    recipe["nodes"][0]["parameters"]["columns"] = [
        "mode_cos",
        "mode_sin",
        "coupled",
    ]
    recipe["nodes"][0]["parameters"]["time_column"] = "time"
    recipe["nodes"][0]["parameters"]["n_modes"] = 2
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post(
            "/production-orders",
            json={
                "name": f"{component} production order",
                "recipe_snapshot": recipe,
                "requested_delivery_format": "bundle",
                "data_bindings": {
                    "reducer.snapshots": {
                        "artifact_id": f"{component.lower()}-snapshots-v1",
                        "uri": reduction_snapshots.as_uri(),
                        "kind": "dataset",
                        "format": "parquet",
                        "version": "v1",
                    }
                },
            },
        )
        assert response.status_code == 202, response.text
        info = _wait_terminal(client, response.json()["job_id"])
        assert info["status"] == "succeeded", info.get("error")
        assert info["config_path"] == ""
        assert info["summary"]["execution_shape"] == "reduction"
        assert info["summary"]["component"] == component
        assert info["summary"]["delivery_type"] == "offline_reduction_bundle"
        assert info["summary"]["delivery_capability"]["available_formats"] == ["bundle"]
        assert info["summary"]["holdout_snapshots"] > 0
        manifest = json.loads(
            next((tmp_path / "jobs" / info["job_id"] / "stages").glob("*.json")).read_text(
                encoding="utf-8"
            )
        )
        assert manifest["execution_runtime"]["executor"] == "node_process"
        assert "workspace_uri" not in manifest["execution_runtime"]

        card = client.get(f"/jobs/{info['job_id']}/card")
        assert card.status_code == 200
        assert card.json()["architecture"] == component
        assert card.json()["artifacts"]["onnx_step_model"] is None

        bundle = client.get(f"/jobs/{info['job_id']}/bundle")
        assert bundle.status_code == 200
        archive_path = tmp_path / f"{component}.zip"
        archive_path.write_bytes(bundle.content)
        with zipfile.ZipFile(archive_path) as archive:
            assert set(archive.namelist()) == {
                "manifest.json",
                "reducer.pt",
                "report.json",
            }
        assert client.get(f"/jobs/{info['job_id']}/model").status_code == 404


@pytest.mark.parametrize(
    ("recipe_name", "component"),
    [
        ("reduction_krylov.yaml", "KrylovReducer"),
        (
            "reduction_balanced_truncation.yaml",
            "BalancedTruncationReducer",
        ),
    ],
)
def test_standalone_rom_production_order(
    tmp_path,
    stable_lti_npz,
    recipe_name,
    component,
):
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / recipe_name).read_text(encoding="utf-8")
    )
    recipe["nodes"][0]["parameters"]["order"] = 6
    recipe["nodes"][0]["parameters"]["frequency_points"] = 32
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post(
            "/production-orders",
            json={
                "name": f"{component} production order",
                "recipe_snapshot": recipe,
                "requested_delivery_format": "bundle",
                "data_bindings": {
                    "reducer.lti_system": {
                        "artifact_id": f"{component.lower()}-lti-v1",
                        "uri": stable_lti_npz.as_uri(),
                        "kind": "lti_system",
                        "format": "npz",
                        "version": "v1",
                    }
                },
            },
        )
        assert response.status_code == 202, response.text
        info = _wait_terminal(client, response.json()["job_id"])
        assert info["status"] == "succeeded", info.get("error")
        assert info["config_path"] == ""
        assert info["summary"]["execution_shape"] == "reduction"
        assert info["summary"]["component"] == component
        assert info["summary"]["delivery_type"] == "offline_rom_bundle"
        assert info["summary"]["delivery_capability"]["available_formats"] == ["bundle"]
        assert info["summary"]["full_order"] == 12
        assert info["summary"]["reduced_order"] == 6
        assert info["summary"]["reduced_stable"] is True
        manifest = json.loads(
            next((tmp_path / "jobs" / info["job_id"] / "stages").glob("*.json")).read_text(
                encoding="utf-8"
            )
        )
        assert manifest["execution_runtime"]["executor"] == "node_process"
        assert "workspace_uri" not in manifest["execution_runtime"]

        card = client.get(f"/jobs/{info['job_id']}/card")
        assert card.status_code == 200
        assert card.json()["extra"]["delivery_type"] == "offline_rom_bundle"

        bundle = client.get(f"/jobs/{info['job_id']}/bundle")
        assert bundle.status_code == 200
        archive_path = tmp_path / f"{component}.zip"
        archive_path.write_bytes(bundle.content)
        with zipfile.ZipFile(archive_path) as archive:
            assert set(archive.namelist()) == {
                "manifest.json",
                "rom.pt",
                "rom_matrices.npz",
                "report.json",
            }
        assert client.get(f"/jobs/{info['job_id']}/model").status_code == 404


def test_real_pipeline_through_service(tmp_path, synth_parquet):
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)  # 默认 DefaultJobRunner
    with TestClient(app) as client:
        resp = client.post(
            "/jobs",
            json={
                "config_path": str(_CONFIG),
                "device": "cpu",
                "overrides": {
                    "source_path": str(synth_parquet),
                    "seq_len": 16,
                    "stride": 8,
                    "epochs": 2,
                    "batch_size": 32,
                    "simplify": False,  # 跳过 onnxsim 提速
                },
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")

        # summary 带 r2 与 onnx 路径
        assert "r2" in info["summary"]
        assert info["summary"]["onnx_step_model"]
        assert info["summary"]["output_asset_count"] == 1
        assert info["summary"]["model_graph"]["output_node"] == "primary_network"

        # FMU 就绪性自检：导出的 ONNX 能在 FMU 模拟器里跑通并测得 p99
        assert info["summary"]["fmu_ready"] is True
        assert info["summary"]["fmu_p99_us"] is not None and info["summary"]["fmu_p99_us"] > 0

        # 事件流可取且形状正确
        events = client.get(f"/jobs/{job_id}/events").json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"

        # 模型卡片记录了 ONNX 交付物
        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["artifacts"]["onnx_step_model"]
        assert card["model_contract"]["output_asset_count"] == 1

        # ONNX step 模型可下载，且是合法 ONNX（protobuf 头）
        r = client.get(f"/jobs/{job_id}/model")
        assert r.status_code == 200
        assert len(r.content) > 0
        # 反序列化校验，确保不是空/损坏文件
        import onnx

        m = onnx.load_from_string(r.content)
        onnx.checker.check_model(m)


def test_real_pipeline_through_isolated_process(tmp_path, synth_parquet):
    app = create_app(
        jobs_dir=tmp_path / "jobs",
        max_workers=1,
        execution_mode="process",
        cancel_grace_seconds=5.0,
        run_timeout_seconds=120.0,
    )
    with TestClient(app) as client:
        response = client.post(
            "/jobs",
            json={
                "config_path": str(_CONFIG),
                "device": "cpu",
                "overrides": {
                    "source_path": str(synth_parquet),
                    "seq_len": 16,
                    "stride": 8,
                    "epochs": 1,
                    "batch_size": 32,
                    "export_onnx": False,
                    "simplify": False,
                },
            },
        )
        assert response.status_code == 202
        info = _wait_terminal(client, response.json()["job_id"])

        assert info["status"] == "succeeded", info.get("error")
        assert info["execution_mode"] == "process"
        assert info["summary"]["best_epoch"] == 1
        assert client.get(f"/jobs/{info['job_id']}/card").status_code == 200
        events = client.get(f"/jobs/{info['job_id']}/events").json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"


def test_graph_native_blackbox_and_pinn_run_without_yaml_config(tmp_path, synth_parquet):
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "blackbox_lstm.yaml").read_text(encoding="utf-8")
    )
    recipe["nodes"].append(
        {
            "node_id": "physics",
            "component": "PINNConstraint",
            "kind": "physics_constraint",
            "parameters": {
                "target_node": "network",
                "equations": ["mass_conservation"],
                "lambda_pde": 0.05,
            },
        }
    )
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post(
            "/production-orders",
            json={
                "name": "Artifact-bound blackbox",
                "recipe_snapshot": recipe,
                "data_bindings": {
                    "network.training_data": {
                        "artifact_id": "e2e-parquet-v1",
                        "uri": synth_parquet.as_uri(),
                        "kind": "dataset",
                        "format": "parquet",
                    }
                },
                "overrides": {
                    "seq_len": 16,
                    "stride": 8,
                    "epochs": 2,
                    "batch_size": 32,
                    "export_onnx": False,
                    "fmu_check": False,
                },
            },
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")
        assert info["config_path"] == ""

        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["artifacts"]["data_source"] == str(synth_parquet)
        assert card["physics"]["pinn_enabled"] is True
        assert card["physics"]["pinn_equations"] == ["mass_conservation"]
        stages = client.get(f"/jobs/{job_id}/stages").json()
        assert len(stages) == 1
        assert stages[0]["status"] == "succeeded"
        assert stages[0]["component"] == "LSTMBlackbox"
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert stages[0]["cache_reusable"] is True
        assert stages[0]["artifact_integrity"]["checkpoint"]["size_bytes"] > 0
        assert Path(stages[0]["artifacts"]["checkpoint"]).exists()


def test_distortion_combined_through_service(tmp_path):
    """进气畸变科目：同时含 model.primary + model.auxiliary → 服务自动走双模型合并轨。

    一次提交同时训练主黑匣 LSTM（自造合成 Parquet 代真实数据）与辅助 POD→GNN 拓扑代理
    （自造合成 cond→畸变场），验证 service → DefaultJobRunner._run_combined →
    主轨 (_run_primary_blackbox) + 辅助轨 (_run_auxiliary_surrogate) 两子轨各产 ONNX，
    顶层 events 合并、顶层 card 聚合两份子卡片，且 /model 交付主黑匣 LSTM step 模型。
    overrides 压到最小规模仅验链路非精度。
    """
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)  # 默认 DefaultJobRunner
    with TestClient(app) as client:
        resp = client.post(
            "/jobs",
            json={
                "config_path": str(_DIST_CONFIG),
                "device": "cpu",
                "overrides": {
                    "epochs": 2,
                    "seq_len": 16,
                    "stride": 8,
                    "batch_size": 32,
                    "simplify": False,
                },
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]

        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")

        # summary 标记合并轨，并带主轨 r2/onnx 与辅助轨 r2
        s = info["summary"]
        assert s["track"] == "combined"
        assert "r2" in s and "auxiliary_r2" in s
        assert s["onnx_step_model"]
        assert s["primary"]["track"] == "primary_blackbox"
        assert s["auxiliary"]["track"] == "auxiliary_surrogate"
        # distortion.yaml 声明 pinn.enabled → 辅助轨叠加空间守恒物理项，记录守恒残差
        assert s["auxiliary"]["pinn_enabled"] is True
        assert s["output_asset_count"] == 1
        assert s["model_graph"]["output_node"] == "model_output"
        cons = s["auxiliary"]["conservation_residual"]
        assert "mass_residual" in cons and "momentum_residual" in cons

        # 顶层事件流合并了两子轨：首行 run_start、末行 run_end，且两模型都出现
        events = client.get(f"/jobs/{job_id}/events").json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"
        models_seen = {e.get("model") for e in events}
        assert {"primary", "auxiliary"} <= models_seen

        # 顶层卡片聚合两份子卡片：主轨 LSTM + 辅助 GNN（含 POD 物理信息）
        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["track"] == "combined"
        assert card["model_contract"]["output_asset_count"] == 1
        assert card["models"]["primary"]["architecture"] == "LSTMBlackbox"
        aux_card = card["models"]["auxiliary"]
        assert aux_card["architecture"] == "GNNTopologyModel"
        assert aux_card["physics"]["pod_modes"] >= 1
        assert aux_card["physics"]["pinn_enabled"] is True
        assert "momentum_conservation" in aux_card["physics"]["pinn_equations"]
        assert "conservation_residual" in aux_card["physics"]

        # /model 交付主黑匣 LSTM step 模型，可下载且合法
        r = client.get(f"/jobs/{job_id}/model")
        assert r.status_code == 200
        import onnx

        m = onnx.load_from_string(r.content)
        onnx.checker.check_model(m)


def test_unified_field_production_order_uses_graph_shape(
    tmp_path,
    staged_field_npz,
):
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "field_surrogate_staged.yaml").read_text(encoding="utf-8")
    )
    network = next(node for node in recipe["nodes"] if node["node_id"] == "network")
    network["parameters"].update(
        {
            "n_rings": 2,
            "n_sectors": 4,
            "hidden_dim": 8,
            "n_layers": 1,
        }
    )
    order_request = {
        "name": "Unified field surrogate",
        "recipe_snapshot": recipe,
        "data_bindings": {
            "pod.snapshots": {
                "artifact_id": "field-training-v1",
                "uri": staged_field_npz.as_uri(),
                "kind": "dataset",
                "format": "npz",
                "version": "v1",
            },
            "network.conditions": {
                "artifact_id": "field-training-v1",
                "uri": staged_field_npz.as_uri(),
                "kind": "dataset",
                "format": "npz",
                "version": "v1",
            },
        },
        "acceptance_criteria": {"r2": 0.9},
        "overrides": {
            "epochs": 2,
            "export_onnx": False,
            "fmu_check": False,
        },
    }
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post(
            "/production-orders",
            json=order_request,
        )
        assert response.status_code == 202, response.text
        ref = response.json()
        info = _wait_terminal(client, ref["job_id"])
        assert info["status"] == "succeeded", info.get("error")

        summary = info["summary"]
        assert summary["execution_shape"] == "field_surrogate"
        assert summary["output_asset_count"] == 1
        assert [stage["component"] for stage in summary["stage_results"]] == [
            "PODReducer",
            "GNNTopologyModel",
            "PODDecoder",
        ]
        manifests = client.get(f"/jobs/{ref['job_id']}/stages").json()
        assert [item["component"] for item in manifests] == [
            "PODReducer",
            "GNNTopologyModel",
            "PODDecoder",
        ]
        assert all(item["status"] == "succeeded" for item in manifests)
        assert all(
            item["execution_request_id"].startswith(f"{ref['job_id']}:stage-") for item in manifests
        )
        assert all(item["execution_envelope"]["schema_version"] == "1.0" for item in manifests)
        assert [item["execution_runtime"]["executor"] for item in manifests] == [
            "node_process",
            "node_process",
            "node_process",
        ]
        assert all("workspace_uri" not in item["execution_runtime"] for item in manifests)
        assert Path(manifests[0]["artifacts"]["checkpoint"]).exists()
        assert Path(manifests[1]["artifacts"]["checkpoint"]).exists()
        pod_output = manifests[0]["output_artifacts"]["coefficients"]
        assert pod_output["kind"] == "stage_output"
        assert pod_output["checksum"].startswith("sha256:")
        assert manifests[1]["inputs"]["coefficients"]["checksum"] == pod_output["checksum"]
        gnn_output = manifests[1]["output_artifacts"]["predicted_coefficients"]
        assert manifests[2]["inputs"]["coefficients"]["checksum"] == gnn_output["checksum"]
        assert gnn_output["version"] == "2.0"

        import torch

        gnn_stage_checkpoint = torch.load(
            manifests[1]["artifacts"]["checkpoint"],
            map_location="cpu",
            weights_only=True,
        )
        assert gnn_stage_checkpoint["schema_version"] == "2.0"
        assert "pod_checkpoint" not in gnn_stage_checkpoint
        assert gnn_stage_checkpoint["pod"]["component"] == "PODReducer"
        assert gnn_stage_checkpoint["pod"]["schema_version"] == "1.0"

        events = client.get(f"/jobs/{ref['job_id']}/events").json()
        assert events[0]["event"] == "run_start"
        assert events[-1]["event"] == "run_end"
        assert all(event["node_id"] == "network" for event in events)
        assert all(event["stage_id"] == "stage-2" for event in events)

        card = client.get(f"/jobs/{ref['job_id']}/card").json()
        assert card["model_contract"]["execution_shape"] == "field_surrogate"
        assert card["model_contract"]["output_asset_count"] == 1
        assert card["artifacts"]["data_source"] == str(staged_field_npz)
        assert card["extra"]["data_loader"] == "npz"
        assert card["extra"]["source_artifact_id"] == "field-training-v1"
        assert card["extra"]["dataset_split"] == {
            "train": 56,
            "validation": 12,
            "holdout": 12,
            "seed": 42,
        }
        assert "models" not in card

        order = client.get(f"/production-orders/{ref['order_id']}").json()
        assert order["order"]["recipe_snapshot"]["graph_id"] == recipe["graph_id"]

        from dsnnml.service.runner import JobContext

        job_dir = tmp_path / "jobs" / ref["job_id"]
        rerun_context = JobContext(
            job_id=ref["job_id"],
            config_path="",
            shared_defaults_path=str(_ROOT / "configs" / "shared_defaults.yaml"),
            device="cpu",
            job_dir=job_dir,
            events_path=job_dir / "events.jsonl",
            card_path=job_dir / "card.json",
            model_path=job_dir / "onnx" / "blackbox_step.onnx",
            overrides=dict(order_request["overrides"]),
            extra={
                "production_order": order["order"],
                "model_graph": recipe,
            },
        )
        rerun_summary = client.app.state.manager._runner(rerun_context)
        assert [stage.get("cache_hit", False) for stage in rerun_summary["stage_results"]] == [
            True,
            True,
            False,
        ]

        restored_manifests = client.get(f"/jobs/{ref['job_id']}/stages").json()
        restored_by_component = {item["component"]: item for item in restored_manifests}
        for component in ("PODReducer", "GNNTopologyModel"):
            restored = restored_by_component[component]
            assert restored["cache_reusable"] is True
            assert restored["cache_hit_count"] == 1
            assert restored["cache_validation"]["status"] == "hit"
            assert restored["outputs"]["stage_state"]["component"] == component
        assert restored_by_component["PODDecoder"]["cache_reusable"] is False

        gnn_checkpoint = Path(restored_by_component["GNNTopologyModel"]["artifacts"]["checkpoint"])
        gnn_checkpoint.write_bytes(gnn_checkpoint.read_bytes() + b"tampered")
        recovered_summary = client.app.state.manager._runner(rerun_context)
        assert [stage.get("cache_hit", False) for stage in recovered_summary["stage_results"]] == [
            True,
            False,
            False,
        ]

        recovered_manifests = client.get(f"/jobs/{ref['job_id']}/stages").json()
        recovered_by_component = {item["component"]: item for item in recovered_manifests}
        assert recovered_by_component["PODReducer"]["cache_hit_count"] == 2
        assert recovered_by_component["GNNTopologyModel"]["cache_validation"] == {
            "status": "miss",
            "reason": "artifact_size_mismatch:checkpoint",
        }

        lineage_dir = tmp_path / "jobs" / "lineage-rerun"
        lineage_context = JobContext(
            job_id="lineage-rerun",
            config_path="",
            shared_defaults_path=str(_ROOT / "configs" / "shared_defaults.yaml"),
            device="cpu",
            job_dir=lineage_dir,
            events_path=lineage_dir / "events.jsonl",
            card_path=lineage_dir / "card.json",
            model_path=lineage_dir / "onnx" / "blackbox_step.onnx",
            overrides=dict(order_request["overrides"]),
            extra={
                "production_order": order["order"],
                "model_graph": recipe,
                "stage_restore_sources": [(ref["job_id"], job_dir / "stages")],
            },
        )
        lineage_summary = client.app.state.manager._runner(lineage_context)
        assert [stage.get("cache_hit", False) for stage in lineage_summary["stage_results"]] == [
            True,
            True,
            False,
        ]
        lineage_manifests = StageManifestStore(lineage_dir / "stages").list()
        lineage_by_component = {item["component"]: item for item in lineage_manifests}
        for component in ("PODReducer", "GNNTopologyModel"):
            imported = lineage_by_component[component]
            assert imported["cache_origin"]["source_job_id"] == ref["job_id"]
            Path(imported["artifacts"]["checkpoint"]).resolve().relative_to(lineage_dir.resolve())
