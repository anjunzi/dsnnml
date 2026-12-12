# dsnnml/training/dataset_version.py
"""数据集版本管理 —— 内容哈希清单 + 版本登记（功能拆分表 1.2 / config `dvc_enabled`）。

轻量自包含版本管理（不依赖外部 DVC 二进制）：对数据源（Parquet 目录/文件）逐文件算
SHA-256，聚合出**数据集指纹**；`register` 把 (version_id, 指纹, 文件清单, 备注) 追加进
JSON 登记簿。同一份数据 → 同一指纹（可复现追溯）；数据变了 → 指纹变，训练卡片/事件流
记录 version_id 即可锁定所用数据。若团队后续统一用 DVC，本清单可直接映射为 .dvc 元数据。
"""

from __future__ import annotations

import hashlib
import json
import typing as _typing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class DatasetVersion:
    version_id: str                          # 指纹前 12 位
    fingerprint: str                         # 数据集级 SHA-256
    n_files: int
    total_bytes: int
    files: _typing.Dict[str, str]                    # 相对路径 → 文件 SHA-256
    created_at: str = ""
    note: str = ""


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint_dataset(source: _typing.Union[str, Path], pattern: str = "*.parquet") -> DatasetVersion:
    """对数据源出内容指纹。source 为文件或目录（目录按 pattern 递归收集，排序保证确定性）。"""
    src = Path(source)
    if src.is_file():
        files = [src]
        base = src.parent
    elif src.is_dir():
        files = sorted(src.rglob(pattern))
        base = src
        if not files:
            raise ValueError(f"目录 {src} 下无 {pattern} 文件")
    else:
        raise ValueError(f"数据源不存在: {src}")

    file_hashes: _typing.Dict[str, str] = {}
    total = 0
    agg = hashlib.sha256()
    for f in files:
        h = _sha256_file(f)
        rel = f.relative_to(base).as_posix()
        file_hashes[rel] = h
        total += f.stat().st_size
        agg.update(f"{rel}:{h}\n".encode())
    fp = agg.hexdigest()
    return DatasetVersion(
        version_id=fp[:12], fingerprint=fp,
        n_files=len(files), total_bytes=total, files=file_hashes,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


class DatasetRegistry:
    """JSON 版本登记簿：register 追加、get/list 查询、verify 校验数据未变。"""

    def __init__(self, registry_path: _typing.Union[str, Path]):
        self.path = Path(registry_path)

    def _load(self) -> _typing.List[dict]:
        if not self.path.is_file():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def register(self, source: _typing.Union[str, Path], *, note: str = "",
                 pattern: str = "*.parquet") -> DatasetVersion:
        """指纹化并登记。同指纹已存在则直接返回既有版本（幂等）。"""
        ver = fingerprint_dataset(source, pattern)
        ver.note = note
        entries = self._load()
        for e in entries:
            if e["fingerprint"] == ver.fingerprint:
                return DatasetVersion(**e)
        entries.append(asdict(ver))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(entries, ensure_ascii=False, indent=1),
                             encoding="utf-8")
        return ver

    def get(self, version_id: str) -> _typing.Union[DatasetVersion, None]:
        for e in self._load():
            if e["version_id"] == version_id:
                return DatasetVersion(**e)
        return None

    def list_versions(self) -> _typing.List[DatasetVersion]:
        return [DatasetVersion(**e) for e in self._load()]

    def verify(self, source: _typing.Union[str, Path], version_id: str,
               pattern: str = "*.parquet") -> bool:
        """校验数据源当前内容是否仍与登记版本一致（训练前防数据被改）。"""
        ver = self.get(version_id)
        if ver is None:
            return False
        return fingerprint_dataset(source, pattern).fingerprint == ver.fingerprint
