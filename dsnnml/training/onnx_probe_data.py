"""Materialized, checksum-bound training-only data for the import probe."""

import copy
import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.training.onnx_import import OnnxImportError

MAX_PROBE_DATA_BYTES = 32 * 1024 * 1024


def probe_artifact(request, target):
    if not isinstance(request, dict) or set(request) != {"training_data", "split"} or request["split"] != "train":
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针仅接受training_data及固定train分区，不接受validation/test。")
    try:
        artifact = ArtifactRef.from_value(request["training_data"])
        metadata = artifact.metadata
        if (artifact.kind != "dataset" or artifact.format != "npz" or not artifact.version.strip()
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.checksum)
                or metadata.get("contract_id") != "grid-supervised-v1"
                or metadata.get("input_variables") != target["input_variables"]
                or metadata.get("target_variables") != target["output_variables"]):
            raise ValueError("invalid probe artifact contract")
        return artifact
    except (ValueError, KeyError, TypeError) as exc:
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据须声明版本、SHA256、NPZ合同和匹配的变量轴顺序。") from exc


def read_probe_source(request, target):
    """No remote fetch, source writes, partition selection or implicit fitting."""
    artifact = probe_artifact(request, target)
    uri = artifact.uri
    parsed = urlparse(uri)
    local_drive = bool(re.match(r"^[A-Za-z]:[\\/]", uri))
    if (uri.startswith(("\\\\", "//")) or parsed.netloc
            or not local_drive and parsed.scheme not in ("", "file")):
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据必须已物化为本地单文件，不读取远程或网络共享。")
    try:
        path = artifact.local_path(verify_checksum=False)
        if path is None:
            raise ValueError("no local probe artifact")
        path = Path(path).absolute()
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("redirected probe artifact")
        if not 0 < path.stat().st_size <= MAX_PROBE_DATA_BYTES:
            raise ValueError("probe byte bound")
        with path.open("rb") as stream:
            raw = stream.read(MAX_PROBE_DATA_BYTES + 1)
        verify_probe_bytes(raw, request, target)
        return raw, copy.deepcopy(request)
    except (ValueError, OSError) as exc:
        if isinstance(exc, OnnxImportError):
            raise
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据文件不可读、重定向或超过32MiB。") from exc


def verify_probe_bytes(raw, request, target):
    artifact = probe_artifact(request, target)
    if not 0 < len(raw) <= MAX_PROBE_DATA_BYTES:
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据字节超过32MiB或为空。")
    digest = hashlib.sha256(raw).hexdigest()
    if artifact.checksum != "sha256:" + digest:
        raise OnnxImportError("ONNX_PROBE_DATA_CHANGED", "探针数据字节与指定SHA256不一致。")
    return digest
