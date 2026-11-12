"""Isolated import previews/probes; no training admission or model publication."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from dsnnml.training.onnx_cnn_mapping import _digest
from dsnnml.training.onnx_import import OnnxImportError, read_model_bytes

_SLOT = threading.BoundedSemaphore(1)
TIMEOUT_SECONDS = 20
MAX_REPORT_BYTES = 2 * 1024 * 1024


def _verify_flat_package_binding(package, raw, target, result):
    """Bounded transport/semantic binding, not model parsing or a signature.

    The worker remaps and checks raw weights. Parent binds the exact returned
    package to that report and this request without loading native model code.
    """
    import io
    import zipfile

    def require(condition):
        if not condition:
            raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "展平制品内容与本次来源、布局或验证证据不一致。")

    try:
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            require(3 < len(infos) <= 128 and len(set(names)) == len(names)
                    and sum(item.file_size for item in infos) <= 64 * 1024 * 1024
                    and all(item.compress_type == zipfile.ZIP_STORED and not item.flag_bits & 1 for item in infos))
            for name, limit in (("manifest.json", 256 * 1024), ("target.json", 256 * 1024),
                                ("evidence.json", MAX_REPORT_BYTES), ("source.onnx", 32 * 1024 * 1024)):
                require(archive.getinfo(name).file_size <= limit)
            manifest = json.loads(archive.read("manifest.json"))
            require(_digest(manifest) == result["initialization"]["manifest_sha256"]
                    and set(manifest["entries"]) == set(names) - {"manifest.json"})
            for name, entry in manifest["entries"].items():
                value = archive.read(name)
                require(len(value) == entry["size"] and hashlib.sha256(value).hexdigest() == entry["sha256"])
            require(archive.read("source.onnx") == raw
                    and _digest(json.loads(archive.read("target.json"))) == _digest(target))
            evidence = json.loads(archive.read("evidence.json"))
        require(_digest(evidence) == _digest({"mapping": result["mapping"],
                "equivalence": result["equivalence"], "probe": result["training_probe"]}))
        mapping, identity = result["mapping"], result["initialization"]
        require(manifest["contract"] == identity["contract"] and manifest["kind"] == "import_initialization"
                and manifest["training_ready"] is False and manifest["resume_supported"] is False
                and manifest["source_sha256"] == identity["source_sha256"]
                and manifest["initial_state_sha256"] == identity["initial_state_sha256"]
                and manifest["normalization"] == "fixed_source_constants"
                and manifest["loss"] == "source_normalized_output_mse"
                and _digest(manifest["normalization_parameters"]) == _digest(mapping["normalization"])
                and manifest["normalization_sha256"] == identity["normalization_sha256"]
                and _digest(manifest["input_layout"]) == _digest(mapping["input_layout"])
                and manifest["input_layout_sha256"] == identity["input_layout_sha256"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
        if isinstance(exc, OnnxImportError):
            raise
        raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "无法绑定展平初始化制品内容。") from exc


def inspect_local_onnx(path, expected_sha256, *, target=None, verify_equivalence=False, training_probe=None,
                       initialization_output=None, normalization_wrapper=False, flattened_input=False):
    """Inspect an exact materialized source snapshot, with no reusable permit.

    The byte limit, process deadline and single slot are not an OS sandbox or
    RSS reservation. External references are never materialized or fetched.
    """
    if type(normalization_wrapper) is not bool or normalization_wrapper and target is None:
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "固定统计包装须使用布尔开关并指定CNN目标。")
    if type(flattened_input) is not bool or flattened_input and (not normalization_wrapper or target is None):
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "展平布局须显式布尔选择、固定源统计及CNN目标。")
    if type(verify_equivalence) is not bool or verify_equivalence and target is None:
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "数值一致性预检须明确提供CNN目标并使用布尔开关。")
    if training_probe is not None and not verify_equivalence:
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "训练探针必须同时启用初始一致性检查。")
    if initialization_output is not None and training_probe is None:
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "初始化制品必须通过本次一致性及训练探针。")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise OnnxImportError("ONNX_CHECKSUM_REQUIRED", "必须提供原始ONNX字节的64位小写SHA256。")
    if not _SLOT.acquire(blocking=False):
        raise OnnxImportError("ONNX_PREVIEW_BUSY", "已有ONNX解析预检运行，请稍后重试。")
    try:
        raw = read_model_bytes(path)
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise OnnxImportError("ONNX_SOURCE_CHANGED", "原始ONNX文件与指定摘要不一致。")
        with tempfile.TemporaryDirectory(prefix="dsnnml-onnx-import-") as directory:
            snapshot, output = Path(directory) / "source.onnx", Path(directory) / "report.json"
            snapshot.write_bytes(raw)
            arguments = [sys.executable, "-m", "dsnnml.service.onnx_import_preview", str(snapshot), str(output)]
            target_digest = None
            probe_digest = None
            if target is not None:
                if not isinstance(target, dict):
                    raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "映射目标须为结构参数对象。")
                try:
                    target_bytes = json.dumps(target, ensure_ascii=False, allow_nan=False,
                                              sort_keys=True, separators=(",", ":")).encode()
                except (TypeError, ValueError) as exc:
                    raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "映射目标须为有限JSON对象。") from exc
                if len(target_bytes) > 256 * 1024:
                    raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "映射目标超过256KiB。")
                target_path = Path(directory) / "target.json"
                target_path.write_bytes(target_bytes)
                target_digest = hashlib.sha256(target_bytes).hexdigest()
                arguments.append(str(target_path))
                if training_probe is not None:
                    from dsnnml.training.onnx_probe_data import read_probe_source

                    data_bytes, request = read_probe_source(training_probe, target)
                    try:
                        probe_bytes = json.dumps(request, ensure_ascii=False, allow_nan=False,
                                                 sort_keys=True, separators=(",", ":")).encode()
                    except (TypeError, ValueError) as exc:
                        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针请求须为有限JSON对象。") from exc
                    if len(probe_bytes) > 256 * 1024:
                        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针请求超过256KiB。")
                    probe_path, data_path = Path(directory) / "probe.json", Path(directory) / "dataset.npz"
                    probe_path.write_bytes(probe_bytes)
                    data_path.write_bytes(data_bytes)
                    probe_digest = hashlib.sha256(probe_bytes).hexdigest()
                    arguments.extend(["initialization" if initialization_output is not None else "training_probe",
                                      str(probe_path), str(data_path)])
                elif verify_equivalence:
                    arguments.append("equivalence")
            if normalization_wrapper:
                arguments.append("--normalization-wrapper")
            if flattened_input:
                arguments.append("--flattened-input")
            completed = subprocess.run(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=False, timeout=TIMEOUT_SECONDS,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if completed.returncode != 0:
                raise OnnxImportError("ONNX_PARSER_FAILED", "隔离ONNX解析进程异常退出。")
            with output.open("rb") as stream:
                report_bytes = stream.read(MAX_REPORT_BYTES + 1)
            if len(report_bytes) > MAX_REPORT_BYTES:
                raise OnnxImportError("ONNX_REPORT_LIMIT", "ONNX解析报告超过大小限制。")
            response = json.loads(report_bytes)
            package = None
            if initialization_output is not None and isinstance(response, dict) and response.get("ok") is True:
                with (Path(directory) / "initialization.zip").open("rb") as stream:
                    package = stream.read(64 * 1024 * 1024 + 1)
                if len(package) > 64 * 1024 * 1024:
                    raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "初始化制品超过64MiB。")
        if not isinstance(response, dict) or type(response.get("ok")) is not bool:
            raise OnnxImportError("ONNX_PARSER_FAILED", "隔离解析报告结构无效。")
        if not response["ok"]:
            raise OnnxImportError(response["code"], response["description_zh"])
        result = response["report"]
        if (result.get("source_sha256") != expected_sha256 or result.get("source_size_bytes") != len(raw)
                or result.get("training_ready") is not False or result.get("structural_status") != "verified"
                or hashlib.sha256(read_model_bytes(path)).hexdigest() != expected_sha256):
            raise OnnxImportError("ONNX_SOURCE_CHANGED", "解析结果或源文件身份发生变化。")
        if target_digest is not None:
            mapping = result.get("mapping", {})
            if (result.get("mapping_request_sha256") != target_digest or mapping.get("training_ready") is not False
                    or mapping.get("mapping_status") != "verified" or mapping.get("source_sha256") != expected_sha256):
                raise OnnxImportError("ONNX_PARSER_FAILED", "隔离映射结果与本次目标请求不一致。")
            if normalization_wrapper:
                request_digest = _digest({"target_sha256": target_digest, "normalization_wrapper": True})
                mapping_contract = "onnx-controlled-cnn-flat-normalized-v1" if flattened_input else "onnx-controlled-cnn-normalized-v1"
                if (result.get("normalization_request_sha256") != request_digest
                        or mapping.get("contract") != mapping_contract
                        or mapping.get("normalization", {}).get("policy") != "fixed_source_constants"):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "隔离归一化映射未绑定本次显式选择。")
            elif mapping.get("contract") != "onnx-controlled-cnn-v1" or "normalization_request_sha256" in result:
                raise OnnxImportError("ONNX_PARSER_FAILED", "默认预检不能接受归一化包装结果。")
            if flattened_input:
                from dsnnml.domain.cnn_geometry import spatial_shape

                if (verify_equivalence != ("equivalence" in result)
                        or (training_probe is not None) != ("training_probe" in result)
                        or (initialization_output is not None) != ("initialization" in result)):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "隔离展平报告包含未请求或尚未开放的检查模式。")
                layout = mapping.get("input_layout", {})
                expected_grid = [len(target["input_variables"]), *spatial_shape(target)]
                if (result.get("layout_request_sha256") != _digest({"target_sha256": target_digest,
                        "normalization_wrapper": True, "flattened_input": True})
                        or result.get("input_layout_sha256") != _digest(layout)
                        or set(layout) != {"policy", "flat_width", "grid_shape", "reshape_shape",
                                          "shape_source", "shape_source_type", "allowzero"}
                        or layout.get("policy") != "flat_channel_first_c_order"
                        or _digest(layout.get("grid_shape")) != _digest(expected_grid)
                        or _digest(layout.get("reshape_shape")) != _digest([-1, *expected_grid])
                        or type(layout.get("flat_width")) is not int or layout["flat_width"] != math.prod(expected_grid)
                        or type(layout.get("allowzero")) is not int or layout["allowzero"] != 0
                        or layout.get("shape_source_type") not in {"constant", "initializer"}
                        or not isinstance(layout.get("shape_source"), str) or not layout["shape_source"]):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "隔离展平映射未绑定本次布局选择、形状或来源。")
            elif ("layout_request_sha256" in result or "input_layout_sha256" in result or "input_layout" in mapping):
                raise OnnxImportError("ONNX_PARSER_FAILED", "网格预检不能接受未请求的展平布局结果。")
            if verify_equivalence:
                equivalence = result.get("equivalence", {})
                if (equivalence.get("initial_equivalence_status") != "passed"
                        or equivalence.get("source_sha256") != expected_sha256
                        or equivalence.get("mapping_sha256") != mapping.get("mapping_sha256")
                        or equivalence.get("mapped_state_sha256") != mapping.get("mapped_state_sha256")
                        or equivalence.get("training_ready") is not False):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "数值一致性结果未绑定本次源与映射身份。")
                equivalence_contract = ("onnx-cnn-flat-normalized-initial-equivalence-v1" if flattened_input
                                        else "onnx-cnn-normalized-initial-equivalence-v1")
                if normalization_wrapper and equivalence.get("contract") != equivalence_contract:
                    raise OnnxImportError("ONNX_PARSER_FAILED", "固定统计数值结果合同无效。")
                if flattened_input and _digest(equivalence.get("input_layout")) != _digest(layout):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "隔离数值比较与映射的展平布局不一致。")
            if probe_digest is not None:
                probe = result.get("training_probe", {})
                if (probe.get("training_probe_status") != "passed" or probe.get("training_ready") is not False
                        or probe.get("probe_updates_discarded") is not True
                        or probe.get("probe_request_sha256") != probe_digest
                        or probe.get("mapping_sha256") != mapping.get("mapping_sha256")
                        or probe.get("source_sha256") != expected_sha256
                        or probe.get("equivalence_sha256") != equivalence.get("equivalence_sha256")
                        or probe.get("initial_state_sha256") != mapping.get("mapped_state_sha256")
                        or probe.get("restored_initial_state_sha256") != mapping.get("mapped_state_sha256")
                        or probe.get("dataset_sha256") != hashlib.sha256(data_bytes).hexdigest()
                        or probe.get("steps") != 1 or probe.get("split") != "train"):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "训练探针结果、数据或初始状态身份不一致。")
                probe_contract = ("onnx-cnn-flat-normalized-training-probe-v1" if flattened_input
                                  else "onnx-cnn-normalized-training-probe-v1")
                if normalization_wrapper and (
                        probe.get("contract") != probe_contract
                        or probe.get("normalization") != "fixed_source_constants"
                        or probe.get("normalization_sha256") != _digest(mapping["normalization"])
                        or probe.get("loss") != "source_normalized_output_mse"):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "固定统计探针未绑定源统计或损失策略。")
                if flattened_input and (_digest(probe.get("input_layout")) != _digest(layout)
                        or probe.get("input_layout_sha256") != _digest(layout)
                        or type(probe.get("steps")) is not int or probe["steps"] != 1
                        or type(probe.get("batch_size")) is not int or probe["batch_size"] != 2
                        or _digest(probe.get("row_indices")) != _digest([0, 1])):
                    raise OnnxImportError("ONNX_PARSER_FAILED", "隔离训练探针的展平布局或固定两行一步范围不一致。")
                # Recheck the source, not just the disposable snapshot.
                read_probe_source(training_probe, target)
        if initialization_output is not None:
            identity = result.get("initialization", {})
            if (package is None or identity.get("sha256") != hashlib.sha256(package).hexdigest()
                    or identity.get("initial_state_sha256") != mapping.get("mapped_state_sha256")
                    or identity.get("source_sha256") != expected_sha256):
                raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "初始化制品未绑定本次源与初始状态。")
            initialization_contract = ("onnx-cnn-flat-normalized-initialization-v1" if flattened_input
                                       else "onnx-cnn-normalized-initialization-v1")
            if normalization_wrapper and (identity.get("contract") != initialization_contract
                    or identity.get("normalization_sha256") != _digest(mapping["normalization"])):
                raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "初始化制品未绑定固定源统计。")
            if flattened_input and (identity.get("input_layout_sha256") != _digest(layout)
                    or identity.get("size_bytes") != len(package)
                    or identity.get("training_ready") is not False or identity.get("resume_supported") is not False):
                raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "初始化制品未绑定展平布局或准入状态。")
            if flattened_input:
                _verify_flat_package_binding(package, raw, target, result)
            # Exclusive creation: never replace an existing artifact. No publication
            # happens until both original sources have passed the final checks.
            destination = Path(initialization_output).absolute()
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=str(destination.parent), prefix=".onnx-init-",
                                                 delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(package)
                    stream.flush()
                    os.fsync(stream.fileno())
                if flattened_input:
                    if hashlib.sha256(read_model_bytes(path)).hexdigest() != expected_sha256:
                        raise OnnxImportError("ONNX_SOURCE_CHANGED", "展平制品发布前源模型发生变化。")
                    read_probe_source(training_probe, target)
                os.link(str(temporary), str(destination))
            finally:
                if temporary is not None:
                    temporary.unlink()
            result["pending_checks"] = ["data_semantics", "order_initialization_contract", "training_admission"]
        return result
    except subprocess.TimeoutExpired as exc:
        raise OnnxImportError("ONNX_PARSER_TIMEOUT", "隔离ONNX解析超过20秒上限。") from exc
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        if isinstance(exc, OnnxImportError):
            raise
        raise OnnxImportError("ONNX_PARSER_FAILED", "无法完成隔离ONNX解析。") from exc
    finally:
        _SLOT.release()


def main():
    from importlib.metadata import version

    from dsnnml.training import onnx_import

    argv = list(sys.argv)
    flattened_input = argv[-1] == "--flattened-input"
    if flattened_input:
        argv.pop()
    normalization_wrapper = argv[-1] == "--normalization-wrapper"
    if normalization_wrapper:
        argv.pop()
    try:
        if (len(argv) not in (3, 4, 5, 7) or normalization_wrapper and len(argv) == 3
                or flattened_input and (not normalization_wrapper or len(argv) not in (4, 5, 7))
                or len(argv) == 7 and argv[4] not in {"training_probe", "initialization"}):
            raise OnnxImportError("ONNX_PARSER_FAILED", "未知隔离预检参数。")
        raw = read_model_bytes(argv[1])
        report = onnx_import.inspect_model_bytes(raw)
        report["parser_identity"] = {
            "implementation_sha256": hashlib.sha256(Path(onnx_import.__file__).read_bytes()).hexdigest(),
            "onnx": version("onnx"), "numpy": version("numpy"), "protobuf": version("protobuf"),
        }
        if len(argv) in (4, 5, 7):
            from dsnnml.training.onnx_cnn_mapping import map_cnn_weights

            with Path(argv[3]).open("rb") as stream:
                target_bytes = stream.read(256 * 1024 + 1)
            if len(target_bytes) > 256 * 1024:
                raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "映射目标超过256KiB。")
            if len(argv) == 7:
                from dsnnml.training.onnx_probe_data import MAX_PROBE_DATA_BYTES
                from dsnnml.training.onnx_training_probe import run_training_probe

                if argv[4] not in {"training_probe", "initialization"}:
                    raise OnnxImportError("ONNX_PARSER_FAILED", "未知隔离预检模式。")
                with Path(argv[5]).open("rb") as stream:
                    probe_bytes = stream.read(256 * 1024 + 1)
                if len(probe_bytes) > 256 * 1024:
                    raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针请求超过256KiB。")
                with Path(argv[6]).open("rb") as stream:
                    data_bytes = stream.read(MAX_PROBE_DATA_BYTES + 1)
                if argv[4] == "initialization":
                    import io
                    import zipfile

                    from dsnnml.training.onnx_initialization import (
                        build_initialization,
                        load_initialization,
                    )

                    package, manifest = build_initialization(raw, json.loads(target_bytes), data_bytes,
                        json.loads(probe_bytes), Path(argv[2]).parent, normalization_wrapper=normalization_wrapper,
                        flattened_input=flattened_input)
                    package_sha = hashlib.sha256(package).hexdigest()
                    _, state = load_initialization(package, package_sha, json.loads(target_bytes),
                                                   normalization_wrapper=normalization_wrapper,
                                                   flattened_input=flattened_input)
                    del state
                    with zipfile.ZipFile(io.BytesIO(package)) as archive:
                        evidence = json.loads(archive.read("evidence.json"))
                    mapping, equivalence, probe = evidence["mapping"], evidence["equivalence"], evidence["probe"]
                    (Path(argv[2]).parent / "initialization.zip").write_bytes(package)
                    report["initialization"] = {"sha256": package_sha, "size_bytes": len(package),
                        "contract": manifest["contract"], "training_ready": False, "resume_supported": False,
                        "source_sha256": manifest["source_sha256"],
                        "initial_state_sha256": manifest["initial_state_sha256"]}
                    if normalization_wrapper:
                        report["initialization"]["normalization_sha256"] = manifest["normalization_sha256"]
                    if flattened_input:
                        report["initialization"]["input_layout_sha256"] = manifest["input_layout_sha256"]
                        report["initialization"]["manifest_sha256"] = _digest(manifest)
                else:
                    mapping, equivalence, probe = run_training_probe(raw, json.loads(target_bytes), data_bytes,
                        json.loads(probe_bytes), Path(argv[2]).parent, normalization_wrapper=normalization_wrapper,
                        flattened_input=flattened_input)
                report.update(equivalence=equivalence, training_probe=probe)
            elif len(argv) == 5:
                from dsnnml.training.onnx_cnn_equivalence import verify_initial_equivalence

                if argv[4] != "equivalence":
                    raise OnnxImportError("ONNX_PARSER_FAILED", "未知隔离预检模式。")
                mapping, equivalence = verify_initial_equivalence(raw, json.loads(target_bytes),
                    normalization_wrapper=normalization_wrapper, flattened_input=flattened_input)
                report["equivalence"] = equivalence
            else:
                mapping, state = map_cnn_weights(raw, json.loads(target_bytes),
                    normalization_wrapper=normalization_wrapper, flattened_input=flattened_input)
                del state  # Preview does not publish weights or create a reusable training parent.
            report.update(mapping=mapping, mapping_request_sha256=hashlib.sha256(target_bytes).hexdigest())
            if normalization_wrapper:
                report["normalization_request_sha256"] = _digest({
                    "target_sha256": report["mapping_request_sha256"], "normalization_wrapper": True})
            if flattened_input:
                report["layout_request_sha256"] = _digest({"target_sha256": report["mapping_request_sha256"],
                    "normalization_wrapper": True, "flattened_input": True})
                report["input_layout_sha256"] = _digest(mapping["input_layout"])
            report["pending_checks"] = (report["equivalence"]["pending_checks"] if "equivalence" in report
                                        else mapping["pending_checks"])
            if "training_probe" in report:
                report["pending_checks"] = report["training_probe"]["pending_checks"]
        result = {"ok": True, "report": report}
    except OnnxImportError as exc:
        result = {"ok": False, "code": exc.code, "description_zh": exc.description_zh}
    Path(argv[2]).write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
