"""Algorithm-owned identification registrations in a trusted operator-only root."""

import hashlib
import json
import os
import re
import tempfile
import uuid
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction.pod_identification_artifact import load_identification_artifact
from dsnnml.service.pod_projection_worker import identify_isolated


class PODIdentificationStore:
    def __init__(self, root):
        self.root = Path(root).absolute()
        if self.root.resolve() != self.root:
            raise ValueError("辨识登记目录不得重定向。")

    def create(self, basis, training, evaluation, *, sample_period_seconds):
        raw, report = identify_isolated(basis, training, evaluation, sample_period_seconds=sample_period_seconds)
        # Validate again at the publishing boundary; never persist a success flag alone.
        _, manifest = load_identification_artifact(raw, expected_sha256=report["artifact_sha256"])
        if manifest["report"] != {key: value for key, value in report.items() if key != "artifact_sha256"}:
            raise ValueError("辨识返回报告与制品不一致。")
        identifier = "podi-" + uuid.uuid4().hex
        record = {"artifact_id": identifier, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve(strict=True) != self.root:
            raise ValueError("辨识登记目录发生重定向。")
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=str(self.root)) as directory:
            stage = Path(directory)
            for name, data in (("identification.zip", raw), ("record.json", encoded)):
                with (stage / name).open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            os.rename(str(stage), str(self.root / identifier))
        return self.get(identifier)

    def _snapshot(self, identifier):
        if not isinstance(identifier, str) or re.fullmatch(r"podi-[0-9a-f]{32}", identifier) is None:
            raise ValueError("辨识登记ID格式无效。")
        directory = self.root / identifier
        for path in (directory, directory / "record.json", directory / "identification.zip"):
            if path.resolve(strict=True) != path:
                raise ValueError("辨识登记与制品不得重定向。")
        with (directory / "record.json").open("rb") as stream:
            encoded = stream.read(4097)
        if len(encoded) > 4096:
            raise ValueError("辨识登记超过大小预算。")
        record = json.loads(encoded)
        if (not isinstance(record, dict) or set(record) != {"artifact_id", "size_bytes", "sha256"}
                or record["artifact_id"] != identifier or type(record["size_bytes"]) is not int
                or not 0 < record["size_bytes"] <= 16 * 1024 * 1024
                or json.dumps(record, sort_keys=True, separators=(",", ":")).encode() != encoded):
            raise ValueError("辨识登记结构无效。")
        with (directory / "identification.zip").open("rb") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) != record["size_bytes"]:
            raise ValueError("辨识包与登记长度不符。")
        _, manifest = load_identification_artifact(raw, expected_sha256=record["sha256"])
        ref = ArtifactRef(artifact_id=identifier, uri=(directory / "identification.zip").as_uri(),
                          kind="model", format="zip", version="1.0", checksum="sha256:" + record["sha256"],
                          metadata={"contract_id": "pod-identified-discrete-v1"})
        return {"artifact": ref.to_dict(), "report": manifest["report"]}, raw

    def get(self, identifier):
        return self._snapshot(identifier)[0]

    def download(self, identifier):
        return self._snapshot(identifier)[1]
