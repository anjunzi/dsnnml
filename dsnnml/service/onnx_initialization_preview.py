"""Read-only isolated validation of a proposed order's initialization artifact."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.domain.onnx_initialization import (
    FLAT_NORMALIZED_CONTRACT,
    NORMALIZED_CONTRACT,
    plan_import_initialization,
)
from dsnnml.service.onnx_import_preview import _SLOT, TIMEOUT_SECONDS
from dsnnml.training.onnx_cnn_mapping import _digest
from dsnnml.training.onnx_import import OnnxImportError

MAX_BYTES = 64 * 1024 * 1024


def _read_source(reference):
    artifact = ArtifactRef.from_value(reference)
    uri = artifact.uri
    parsed = urlparse(uri)
    if (uri.startswith(("\\\\", "//")) or parsed.netloc
            or not re.match(r"^[A-Za-z]:[\\/]", uri) and parsed.scheme not in ("", "file")):
        raise ValueError("初始化制品必须已经物化为本地单文件，不读取网络共享或远程URI。")
    path = artifact.local_path(verify_checksum=False)
    if path is None or not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("初始化制品必须为无重定向的绝对本地路径。")
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError("初始化制品须非空且不超过64MiB。")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or artifact.checksum != "sha256:" + hashlib.sha256(raw).hexdigest():
        raise ValueError("初始化制品与固定摘要不一致。")
    return raw


def inspect_order_initialization(profile, order):
    """No training, Run, publication, or proof of external source authorization."""
    plan = plan_import_initialization(profile, order)
    if not _SLOT.acquire(blocking=False):
        raise OnnxImportError("ONNX_PREVIEW_BUSY", "已有ONNX预检运行，请稍后重试。")
    try:
        raw = _read_source(plan["source"]["artifact"])
        with tempfile.TemporaryDirectory(prefix="dsnnml-onnx-init-check-") as directory:
            root = Path(directory)
            (root / "initialization.zip").write_bytes(raw)
            plan_bytes = json.dumps(plan, ensure_ascii=False, allow_nan=False).encode()
            if len(plan_bytes) > 256 * 1024:
                raise ValueError("初始化规划超过256KiB。")
            (root / "plan.json").write_bytes(plan_bytes)
            completed = subprocess.run([sys.executable, "-m", "dsnnml.service.onnx_initialization_preview", directory],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_SECONDS, check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if completed.returncode:
                raise ValueError("初始化制品隔离验证失败。")
            with (root / "report.json").open("rb") as stream:
                report_bytes = stream.read(64 * 1024 + 1)
            if len(report_bytes) > 64 * 1024:
                raise ValueError("初始化报告超过64KiB。")
            report = json.loads(report_bytes)
        if (report["initialization_sha256"] != plan["initialization_sha256"]
                or report["artifact_sha256"] != hashlib.sha256(raw).hexdigest()
                or report["artifact_status"] != "verified" or report["training_ready"] is not False):
            raise ValueError("初始化报告未绑定本次生产单或制品。")
        if plan["source"]["contract"] in (NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT) and (
                report.get("normalization") != "fixed_source_constants"
                or report.get("loss") != "source_normalized_output_mse"
                or not isinstance(report.get("normalization_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", report["normalization_sha256"]) is None):
            raise ValueError("初始化报告未绑定固定源统计。")
        if plan["source"]["contract"] == FLAT_NORMALIZED_CONTRACT:
            layout = report.get("input_layout", {})
            grid = [len(plan["target"]["input_variables"]), *spatial_shape(plan["target"])]
            if (not isinstance(layout, dict) or report.get("input_layout_sha256") != _digest(layout)
                    or layout.get("policy") != "flat_channel_first_c_order"
                    or _digest(layout.get("grid_shape")) != _digest(grid)
                    or _digest(layout.get("reshape_shape")) != _digest([-1, *grid])):
                raise ValueError("初始化报告未绑定订单展平布局。")
        _read_source(plan["source"]["artifact"])
        return {"plan": plan, **report,
                "pending_checks": ["trusted_source_binding", "training_admission"]}
    except subprocess.TimeoutExpired as exc:
        raise OnnxImportError("ONNX_PARSER_TIMEOUT", "初始化制品隔离验证超过20秒。") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "初始化制品隔离验证未通过。") from exc
    finally:
        _SLOT.release()


def main():
    from dsnnml.training.onnx_initialization import load_initialization

    root = Path(sys.argv[1])
    with (root / "plan.json").open("rb") as stream:
        plan_bytes = stream.read(256 * 1024 + 1)
    if len(plan_bytes) > 256 * 1024:
        raise ValueError("plan bound")
    plan = json.loads(plan_bytes)
    with (root / "initialization.zip").open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    expected = plan["source"]["artifact"]["checksum"][7:]
    flattened = plan["source"]["contract"] == FLAT_NORMALIZED_CONTRACT
    normalized = plan["source"]["contract"] in (NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT)
    manifest, state = load_initialization(raw, expected, plan["target"], normalization_wrapper=normalized,
                                          flattened_input=flattened)
    del state
    report = {"initialization_sha256": plan["initialization_sha256"], "artifact_sha256": expected,
              "initial_state_sha256": manifest["initial_state_sha256"], "artifact_status": "verified",
              "training_ready": False, "resume_supported": False}
    if normalized:
        report.update({key: manifest[key] for key in ("normalization", "normalization_sha256", "loss")})
    if flattened:
        report.update(input_layout=manifest["input_layout"], input_layout_sha256=manifest["input_layout_sha256"])
    (root / "report.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
