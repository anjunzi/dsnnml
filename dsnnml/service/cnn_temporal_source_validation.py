"""Single-concurrency timed CPU source preview; no jobs or source mutation."""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

TIMEOUT_SECONDS = 45
MAX_REQUEST_BYTES = 1024 * 1024
MAX_REPORT_BYTES = 1024 * 1024
_SLOT = threading.BoundedSemaphore(1)
_CPU_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}


def _failure(code="CNN_TEMPORAL_SOURCE_INVALID"):
    from dsnnml.service.errors import error_payload

    messages = {"CNN_TEMPORAL_GRAPH_INVALID": "CNN→LSTM配方预检未通过；请核对两节点角色/连线、固定来源、数据、物理轴和LSTM参数规模。",
        "CNN_TEMPORAL_SOURCE_BUSY": "已有CNN来源预检在执行，请稍后重试。",
        "CNN_TEMPORAL_SOURCE_TOO_LARGE": "来源预检请求超过1 MiB上限。",
        "CNN_TEMPORAL_SOURCE_TIMEOUT": "CNN来源预检超时，子进程已终止；未判定通过。",
        "CNN_TEMPORAL_SOURCE_FAILED": "CNN来源预检进程或报告异常；未判定通过。"}
    return {"valid": False, "report": None, "production_training_supported": True,
            "error_items": [error_payload(code, messages.get(code,
                "CNN来源或时序数据预检未通过；请核对成功非HPO来源、完成阶段、摘要、结构和物理轴。"),
                component="CNNFieldEncoder", field="recipe_snapshot" if code == "CNN_TEMPORAL_GRAPH_INVALID" else "source_or_dataset",
                retryable=code in {"CNN_TEMPORAL_SOURCE_BUSY", "CNN_TEMPORAL_SOURCE_TIMEOUT"})]}


def _validate(request):
    from dsnnml.service.cnn_temporal_source import _hash, load_cnn_temporal_source
    from dsnnml.service.cnn_temporal_validation import validate_cnn_temporal_data

    graph_mode = isinstance(request.get("body"), dict) and "recipe_snapshot" in request["body"]
    try:
        body = request["body"]
        graph = None
        if "recipe_snapshot" in body:
            from dsnnml.domain.cnn_temporal_graph import validate_cnn_temporal_graph

            graph = validate_cnn_temporal_graph(body["recipe_snapshot"], source_job_id=Path(request["parent"]).name)
            body = {"artifact": body["artifact"], "parameters": graph["metadata"]["cnn_temporal_data"],
                    "expected_source_identity": graph["nodes"][0]["parameters"]["expected_source_identity"]}
        data = validate_cnn_temporal_data(body["artifact"], body["parameters"])
        encoder, source = load_cnn_temporal_source(Path(request["parent"]), data["parameters"], data["file_sha256"],
            expected_source_identity=body.get("expected_source_identity"))
        identity = _hash({"contract": "cnn-temporal-binding-v1", "source_identity": source["source_identity"],
                          "dataset_identity": data["dataset_identity"]})
        report = {"source": source, "data": data, "binding_identity": identity}
        if graph is not None:
            from dsnnml.domain.artifacts import ArtifactRef
            from dsnnml.domain.cnn_temporal_graph import CONTRACT
            from dsnnml.domain.cnn_temporal_training import training_structure

            ref = ArtifactRef.from_value(body["artifact"])
            width, count = encoder.feature_dim, 0
            for hidden in training_structure(graph["nodes"][1]["parameters"])["hidden_dims"]:
                count += 4 * hidden * (width + hidden + 2)
                width = hidden
            targets = len(data["parameters"]["target_variables"])
            count += (width + 1) * targets
            if targets > 1024 or count > 5_000_000:
                raise ValueError("CNN temporal graph exceeds LSTM parameter/output budget")
            descriptor = {"contract": CONTRACT, "recipe_snapshot": graph, "binding_identity": identity,
                          "artifact_id": ref.artifact_id, "dataset_version": ref.version, "dataset_sha256": data["file_sha256"]}
            report.update(contract=CONTRACT, recipe_snapshot=graph, recipe_identity=_hash(descriptor),
                          artifact_identity={key: descriptor[key] for key in ("artifact_id", "dataset_version", "dataset_sha256")},
                          dimensions={"feature_dim": encoder.feature_dim, "target_dim": targets,
                                      "sequence_length": data["parameters"]["sequence_length"], "lstm_trainable_parameters": count},
                          runtime_resource_admission_verified=False)
        return {"valid": True, "report": report,
                "production_training_supported": True, "error_items": []}
    except Exception:
        # Never expose local paths, pickle errors or raw source contents.
        return _failure("CNN_TEMPORAL_GRAPH_INVALID" if graph_mode else "CNN_TEMPORAL_SOURCE_INVALID")


def cnn_temporal_source_report(parent, body, *, read_guard=None):
    """Only parent directories resolved by JobManager may reach this seam."""
    if not _SLOT.acquire(blocking=False):
        return _failure("CNN_TEMPORAL_SOURCE_BUSY")
    try:
        request = json.dumps({"parent": str(Path(parent).absolute()), "body": body}, allow_nan=False).encode()
        if len(request) > MAX_REQUEST_BYTES:
            return _failure("CNN_TEMPORAL_SOURCE_TOO_LARGE")
        from dsnnml.domain.artifacts import ArtifactRef
        from dsnnml.inference.storage_scope import require_independent_path

        guard = read_guard or require_independent_path
        guard(parent)
        local = ArtifactRef.from_value(body["artifact"]).local_uri_path()
        if local is not None:
            guard(local)
        with tempfile.TemporaryDirectory(prefix="dsnnml-cnn-source-") as directory:
            output = Path(directory) / "report.json"
            module = "dsnnml.service.cnn_temporal_source_validation"
            if os.name == "nt" or sys.platform.startswith("linux"):
                if os.name == "nt":
                    from dsnnml.service.anomaly_preview_process import run_owned_preview
                else:
                    from dsnnml.service.linux_preview_process import (
                        run_linux_preview as run_owned_preview,
                    )

                # The module consumes stdin before loading data or Torch.
                # Supervision sends that input only after owned containment;
                # its IO thread also bounds a child that never reads the pipe.
                # Configure only the child, never the embedding service host.
                bootstrap = ("import os,runpy,sys\n"
                             f"os.environ.update({_CPU_ENV!r})\n"
                             "name=sys.argv.pop(1)\nrunpy.run_module(name,run_name='__main__')\n")
                command = [sys.executable, "-B", "-c", bootstrap, module, str(output)]
                observation = run_owned_preview(command, request=request, timeout=TIMEOUT_SECONDS)
                if observation["timed_out"]:
                    raise subprocess.TimeoutExpired(command, TIMEOUT_SECONDS)
                exitcode = observation["tree"]["exitcode"]
            else:
                completed = subprocess.run([sys.executable, "-B", "-m", module, str(output)],
                    input=request, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=TIMEOUT_SECONDS, check=False, env={**os.environ, **_CPU_ENV})
                exitcode = completed.returncode
            if exitcode != 0 or not output.is_file():
                return _failure("CNN_TEMPORAL_SOURCE_FAILED")
            with output.open("rb") as stream:
                raw = stream.read(MAX_REPORT_BYTES + 1)
            if len(raw) > MAX_REPORT_BYTES:
                return _failure("CNN_TEMPORAL_SOURCE_FAILED")
            from dsnnml.service.schemas import CnnTemporalSourceValidationResult

            result = CnnTemporalSourceValidationResult(**json.loads(raw))
            if result.valid:
                if (result.error_items or result.report is None
                        or result.report["source"]["source_job_id"] != Path(parent).name
                        or result.report["source"]["source_weights_verified"] is not True
                        or result.report["source"]["production_training_supported"] is not True):
                    return _failure("CNN_TEMPORAL_SOURCE_FAILED")
                if "recipe_snapshot" in body:
                    from dsnnml.domain.cnn_temporal_graph import (
                        CONTRACT,
                        validate_cnn_temporal_graph,
                    )

                    normalized = validate_cnn_temporal_graph(body["recipe_snapshot"], source_job_id=Path(parent).name)
                    if (result.report.get("contract") != CONTRACT or result.report.get("recipe_snapshot") != normalized
                            or not isinstance(result.report.get("recipe_identity"), str)
                            or not re.fullmatch("[0-9a-f]{64}", result.report["recipe_identity"])
                            or result.report["source"]["source_identity"] != normalized["nodes"][0]["parameters"]["expected_source_identity"]
                            or result.report["data"]["parameters"] != normalized["metadata"]["cnn_temporal_data"]
                            or result.report.get("runtime_resource_admission_verified") is not False):
                        return _failure("CNN_TEMPORAL_SOURCE_FAILED")
            elif result.report is not None or not result.error_items:
                return _failure("CNN_TEMPORAL_SOURCE_FAILED")
            return result.model_dump()
    except subprocess.TimeoutExpired:
        return _failure("CNN_TEMPORAL_SOURCE_TIMEOUT")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return _failure("CNN_TEMPORAL_SOURCE_FAILED")
    finally:
        _SLOT.release()


if __name__ == "__main__":
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        sys.exit(2)
    result = _validate(json.loads(raw))
    Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
