"""Algorithm-owned initialization registry, not a business asset database.

Only create() can register an artifact, by running current source validation and
the bounded probe. No API for trusting caller-supplied packages or pass flags.
The configured root must be writable only by trusted service operators.
"""

import copy
import hashlib
import json
import os
import re
import tempfile
import uuid
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.onnx_initialization import (
    CONTRACT,
    FLAT_NORMALIZED_CONTRACT,
    NORMALIZED_CONTRACT,
    plan_import_initialization,
    validate_import_training_data,
)
from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.service.onnx_initialization_preview import _read_source, inspect_order_initialization
from dsnnml.training.onnx_import import OnnxImportError

_ID = re.compile(r"oni-[0-9a-f]{32}")


def inspect_registered_order(jobs_dir, profile, order):
    """Sanitize storage failures at admission/execution boundaries."""
    plan = plan_import_initialization(profile, order)
    try:
        validate_import_training_data(plan, order["data_bindings"][plan["source"]["node_id"] + ".training_data"])
    except (ValueError, KeyError, TypeError) as exc:
        raise OnnxImportError("ONNX_TRAINING_DATA_INVALID", "训练数据版本、摘要或有序变量声明与导入目标不一致。") from exc
    try:
        return OnnxInitializationStore(Path(jobs_dir) / ".onnx-initializations").inspect_order(profile, order)
    except OnnxImportError:
        raise
    except FileNotFoundError as exc:
        raise OnnxImportError("ONNX_INITIALIZATION_NOT_FOUND", "服务登记的初始化来源不存在或不完整。") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "订单初始化来源与服务登记或实际制品不一致。") from exc


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class OnnxInitializationStore:
    def __init__(self, root):
        self.root = Path(root).absolute()
        if self.root.resolve() != self.root:
            raise ValueError("初始化注册目录不能重定向。")

    def create(self, path, expected_sha256, *, target, training_probe, normalization_wrapper=False, flattened_input=False):
        """Publish a newly verified source. No training job or database mutation."""
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve(strict=True) != self.root:
            raise ValueError("初始化注册目录发生重定向。")
        target = copy.deepcopy(target)
        identifier = "oni-" + uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=str(self.root)) as temporary:
            stage = Path(temporary)
            report = inspect_local_onnx(path, expected_sha256, target=target,
                verify_equivalence=True, training_probe=training_probe, initialization_output=stage / "initialization.zip",
                normalization_wrapper=normalization_wrapper, flattened_input=flattened_input)
            identity = report["initialization"]
            contract = NORMALIZED_CONTRACT if normalization_wrapper else CONTRACT
            if flattened_input:
                contract = FLAT_NORMALIZED_CONTRACT
            if identity["contract"] != contract:
                raise ValueError("初始化制品合同与登记选择不一致。")
            record = {"contract": contract, "artifact_id": identifier, "target": target,
                      "target_sha256": hashlib.sha256(_json(target)).hexdigest(),
                      "package_sha256": identity["sha256"], "package_size": identity["size_bytes"],
                      "initial_state_sha256": identity["initial_state_sha256"],
                      "source_sha256": identity["source_sha256"], "training_ready": False}
            if normalization_wrapper:
                record["normalization_sha256"] = identity["normalization_sha256"]
            if flattened_input:
                record["input_layout"] = copy.deepcopy(report["mapping"]["input_layout"])
                record["input_layout_sha256"] = identity["input_layout_sha256"]
            with (stage / "record.json").open("xb") as stream:
                stream.write(_json(record))
                stream.flush()
                os.fsync(stream.fileno())
            # A complete nonempty directory becomes visible in one rename. Failed
            # validation leaves only a private staging directory, cleaned above.
            os.rename(str(stage), str(self.root / identifier))
        return self.get(identifier)

    def get(self, identifier):
        """Resolve server-owned identity. Never take a URI from a client record."""
        if not isinstance(identifier, str) or _ID.fullmatch(identifier) is None:
            raise ValueError("初始化制品ID格式无效。")
        directory = self.root / identifier
        if directory.resolve(strict=True) != directory or not directory.is_dir():
            raise ValueError("初始化制品目录缺失或重定向。")
        record_path = directory / "record.json"
        if record_path.resolve(strict=True) != record_path:
            raise ValueError("初始化登记文件不可重定向。")
        with record_path.open("rb") as stream:
            raw = stream.read(256 * 1024 + 1)
        if len(raw) > 256 * 1024:
            raise ValueError("初始化登记超过256KiB。")
        record = json.loads(raw)
        expected_keys = {"contract", "artifact_id", "target", "target_sha256", "package_sha256", "package_size",
                         "initial_state_sha256", "source_sha256", "training_ready"}
        digest_keys = ["package_sha256", "initial_state_sha256", "source_sha256"]
        flattened = isinstance(record, dict) and record.get("contract") == FLAT_NORMALIZED_CONTRACT
        normalized = isinstance(record, dict) and record.get("contract") in (NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT)
        if normalized:
            expected_keys.add("normalization_sha256")
            digest_keys.append("normalization_sha256")
        if flattened:
            expected_keys.update({"input_layout", "input_layout_sha256"})
            digest_keys.append("input_layout_sha256")
        if (not isinstance(record, dict) or set(record) != expected_keys
                or record["contract"] not in (CONTRACT, NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT)
                or record["artifact_id"] != identifier or record["training_ready"] is not False
                or record["target_sha256"] != hashlib.sha256(_json(record["target"])).hexdigest()
                or any(not isinstance(record[key], str) or re.fullmatch(r"[0-9a-f]{64}", record[key]) is None
                       for key in digest_keys)):
            raise ValueError("初始化登记身份无效。")
        if flattened and (not isinstance(record["input_layout"], dict)
                or record["input_layout_sha256"] != hashlib.sha256(_json(record["input_layout"])).hexdigest()):
            raise ValueError("展平布局与服务登记摘要不一致。")
        artifact = ArtifactRef(artifact_id=identifier, uri=(directory / "initialization.zip").as_uri(),
            kind="model_initialization", format="zip", version="1.0", checksum="sha256:" + record["package_sha256"],
            metadata={"contract_id": record["contract"]})
        package = _read_source(artifact.to_dict())
        if type(record["package_size"]) is not int or len(package) != record["package_size"]:
            raise ValueError("初始化包大小与登记不一致。")
        result = {"artifact": artifact.to_dict(), "target": record["target"],
                  "initial_state_sha256": record["initial_state_sha256"], "training_ready": False}
        if normalized:
            result.update(normalization="fixed_source_constants", normalization_sha256=record["normalization_sha256"],
                          loss="source_normalized_output_mse")
        if flattened:
            result.update(input_layout=record["input_layout"], input_layout_sha256=record["input_layout_sha256"])
        return result

    def inspect_order(self, profile, order):
        """Compare full submitted ref with registration, then isolated revalidation.

        This proves service registration and current bytes, not tenant permission
        or a reusable execution permit. Admission must still validate the order.
        """
        plan = plan_import_initialization(profile, order)
        registered = self.get(plan["source"]["artifact"]["artifact_id"])
        if (registered["artifact"] != plan["source"]["artifact"]
                or registered["target"] != plan["target"]):
            raise ValueError("订单初始化来源或目标与服务登记不一致。")
        report = inspect_order_initialization(profile, order)
        if report["initial_state_sha256"] != registered["initial_state_sha256"]:
            raise ValueError("初始化状态与服务登记不一致。")
        if plan["source"]["contract"] in (NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT) and any(
                report.get(key) != registered[key] for key in ("normalization", "normalization_sha256", "loss")):
            raise ValueError("固定统计或损失策略与服务登记不一致。")
        if plan["source"]["contract"] == FLAT_NORMALIZED_CONTRACT and (
                report.get("input_layout_sha256") != registered["input_layout_sha256"]
                or _json(report.get("input_layout")) != _json(registered["input_layout"])):
            raise ValueError("展平布局与服务登记不一致。")
        # Revalidate registration after child completion as well as package bytes.
        if self.get(registered["artifact"]["artifact_id"]) != registered:
            raise ValueError("初始化登记在验证期间发生变化。")
        report["service_registration"] = "verified"
        report["pending_checks"] = ["training_admission"]
        return report
