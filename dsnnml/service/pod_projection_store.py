"""Algorithm-owned atomic projection registrations; trusted local root only."""

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_projection_worker import build_isolated


class PODProjectionStore:
    def __init__(self, root):
        self.root = Path(root).absolute()
        if self.root.resolve() != self.root:
            raise ValueError("投影登记目录不得重定向。")

    def create(self, source, basis, *, sample_period_seconds):
        package, provenance = build_isolated(source, basis, sample_period_seconds=sample_period_seconds)
        identifier = "podp-" + uuid.uuid4().hex
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve(strict=True) != self.root:
            raise ValueError("投影登记目录发生重定向。")
        record = {"artifact_id": identifier, "size_bytes": len(package), "provenance": provenance}
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=str(self.root)) as directory:
            stage = Path(directory)
            for name, raw in (("projection.zip", package), ("record.json", json.dumps(record,
                    ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8"))):
                with (stage / name).open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            os.rename(str(stage), str(self.root / identifier))
        return self.get(identifier)

    def _snapshot(self, identifier):
        if not isinstance(identifier, str) or re.fullmatch(r"podp-[0-9a-f]{32}", identifier) is None:
            raise ValueError("投影登记ID格式无效。")
        directory = self.root / identifier
        for path in (directory, directory / "record.json", directory / "projection.zip"):
            if path.resolve(strict=True) != path:
                raise ValueError("投影登记及制品不得重定向。")
        with (directory / "record.json").open("rb") as stream:
            encoded = stream.read(2 * 1024 * 1024 + 1)
        if len(encoded) > 2 * 1024 * 1024:
            raise ValueError("投影登记超过大小预算。")
        record = json.loads(encoded)
        if (not isinstance(record, dict) or set(record) != {"artifact_id", "size_bytes", "provenance"}
                or record["artifact_id"] != identifier or type(record["size_bytes"]) is not int
                or not 0 < record["size_bytes"] <= 64 * 1024 * 1024):
            raise ValueError("投影登记结构错误。")
        report = record["provenance"]
        if (not isinstance(report, dict) or set(report) != {"contract", "source", "basis", "artifact_sha256",
                "sample_period_seconds", "training_performed"}
                or report["contract"] != "pod-projection-build-v1" or report["training_performed"] is not False
                or not isinstance(report["artifact_sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", report["artifact_sha256"]) is None):
            raise ValueError("投影登记来源结构错误。")
        for name in ("source", "basis"):
            item = report[name]
            if (not isinstance(item, dict) or set(item) != {"artifact_id", "version", "checksum"}
                    or any(not isinstance(v, str) or not v.strip() for v in item.values())
                    or re.fullmatch(r"sha256:[0-9a-f]{64}", item["checksum"]) is None):
                raise ValueError("投影来源身份无效。")
        period = report["sample_period_seconds"]
        if isinstance(period, bool) or not isinstance(period, (int, float)) or not math.isfinite(period) or period <= 0:
            raise ValueError("投影登记周期无效。")
        with (directory / "projection.zip").open("rb") as stream:
            package = stream.read(64 * 1024 * 1024 + 1)
        if len(package) != record["size_bytes"] or hashlib.sha256(package).hexdigest() != report["artifact_sha256"]:
            raise ValueError("投影包与登记摘要不一致。")
        artifact = ArtifactRef(artifact_id=identifier, uri=(directory / "projection.zip").as_uri(),
                               kind="model", format="zip", version="1.0",
                               checksum="sha256:" + report["artifact_sha256"],
                               metadata={"contract_id": "pod-source-projection-v1"})
        return {"artifact": artifact.to_dict(), "provenance": report}, package

    def get(self, identifier):
        return self._snapshot(identifier)[0]

    def download(self, identifier):
        # Serve the verified bytes, not a path reopened after validation.
        return self._snapshot(identifier)[1]
