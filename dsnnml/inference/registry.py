"""Immutable inference registrations in a trusted, algorithm-owned local directory.

Completed directories are published by rename; pending directories are never loaded.
This is not a business asset catalogue or a session checkpoint store.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .storage_scope import require_independent_path

MAX_MODEL_BYTES = 128 * 1024 * 1024


class RegistryError(ValueError):
    pass


def validate_model_id(model_id):
    if not isinstance(model_id, str) or not model_id or model_id != model_id.strip() or len(model_id) > 128:
        raise RegistryError("模型ID须为1至128字符的非空、无首尾空白字符串")
    try:
        model_id.encode("utf-8")
    except UnicodeError as exc:
        raise RegistryError("模型ID必须为有效UTF-8字符串") from exc


class ModelRegistry:
    def __init__(self, root):
        self.root = Path(root).absolute()
        require_independent_path(self.root)
        if self.root.resolve() != self.root:
            raise RegistryError("推理登记目录不得重定向")

    @staticmethod
    def _key(model_id):
        validate_model_id(model_id)
        return hashlib.sha256(model_id.encode("utf-8")).hexdigest()

    @staticmethod
    def _plain(path):
        require_independent_path(path)
        if path.resolve(strict=True) != path or path.is_symlink():
            raise RegistryError("推理登记文件不得重定向")

    def _read(self, directory):
        self._plain(self.root)
        self._plain(directory)
        record_path, model_path = directory / "record.json", directory / "model.onnx"
        self._plain(record_path)
        self._plain(model_path)
        with record_path.open("rb") as stream:
            encoded = stream.read(4097)
        if len(encoded) > 4096:
            raise RegistryError("推理登记记录超出预算")
        record = json.loads(encoded.decode("utf-8"))
        if (not isinstance(record, dict)
                or set(record) != {"schema_version", "model_id", "model_sha256", "size_bytes"}
                or type(record["schema_version"]) is not int or record["schema_version"] != 1):
            raise RegistryError("推理登记记录格式无效")
        if self._key(record["model_id"]) != directory.name:
            raise RegistryError("推理登记ID与目录不匹配")
        if type(record["size_bytes"]) is not int or not 0 < record["size_bytes"] <= MAX_MODEL_BYTES:
            raise RegistryError("推理登记大小无效")
        with model_path.open("rb") as stream:
            raw = stream.read(MAX_MODEL_BYTES + 1)
        if len(raw) != record["size_bytes"] or hashlib.sha256(raw).hexdigest() != record["model_sha256"]:
            raise RegistryError("推理登记模型大小或摘要不匹配")
        return record["model_id"], raw

    def snapshots(self):
        """Yield verified byte snapshots; fail closed on any completed invalid record."""
        if not self.root.exists():
            return
        self._plain(self.root)
        for directory in sorted(self.root.iterdir()):
            if directory.name.startswith(".pending-"):
                continue
            if re.fullmatch(r"[0-9a-f]{64}", directory.name) is None or not directory.is_dir():
                raise RegistryError("推理登记目录包含非登记内容，请使用专用目录")
            yield self._read(directory)

    def put(self, model_id, raw):
        """Publish once. Same ID/bytes is idempotent; never replace a completed directory."""
        require_independent_path(self.root)
        destination = self.root / self._key(model_id)
        if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_MODEL_BYTES:
            raise RegistryError("登记模型须为不超过128MiB的自包含ONNX字节")
        self.root.mkdir(parents=True, exist_ok=True)
        self._plain(self.root)
        digest = hashlib.sha256(raw).hexdigest()

        def existing():
            found_id, found = self._read(destination)
            if found_id != model_id or found != raw:
                raise RegistryError("持久化模型ID已绑定其它字节版本，不可覆盖")

        if destination.exists():
            existing()
            return
        record = {"schema_version": 1, "model_id": model_id,
                  "model_sha256": digest, "size_bytes": len(raw)}
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=str(self.root)) as temporary:
            stage = Path(temporary)
            for name, value in (("model.onnx", raw), ("record.json", json.dumps(
                    record, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8"))):
                with (stage / name).open("xb") as stream:
                    stream.write(value)
                    stream.flush()
                    os.fsync(stream.fileno())
            try:
                os.rename(str(stage), str(destination))
            except OSError:
                if not destination.exists():
                    raise
                existing()  # A concurrent publisher may have won; compare, never overwrite.
