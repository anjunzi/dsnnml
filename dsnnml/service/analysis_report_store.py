"""Content-addressed algorithm reports, not a business asset database."""

import json
import os
import re
import tempfile
from pathlib import Path

from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.sensitivity_source import _digest

MAX_REPORT_BYTES = 2 * 1024 * 1024


class AnalysisReportStore:
    def __init__(self, root, *, contract, access_guard=None):
        from dsnnml.inference.storage_scope import require_independent_path

        self.root = Path(root).absolute()
        self.contract = contract
        self._access_guard = access_guard or require_independent_path

    def _root(self, create=False):
        self._access_guard(self.root)
        if self.root.resolve() != self.root:
            raise ValueError("report directory must not redirect")
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve() != self.root:
            raise ValueError("report directory changed")
        self._access_guard(self.root)

    def _verify(self, report):
        if not isinstance(report, dict) or report.get("contract") != self.contract:
            raise ValueError("invalid analysis report contract")
        digest = report.get("report_sha256")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or _digest({k: v for k, v in report.items() if k != "report_sha256"}) != digest):
            raise ValueError("analysis report digest mismatch")
        return digest

    def put(self, report):
        digest = self._verify(report)
        raw = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_REPORT_BYTES:
            raise ValueError("analysis report size budget exceeded")
        self._root(create=True)
        target = self.root / (digest + ".json")
        self._access_guard(target)
        if target.exists() or target.is_symlink():
            if self.get(digest) != report:
                raise ValueError("existing report conflicts with content identity")
            return digest
        descriptor, name = tempfile.mkstemp(prefix=".pending-", suffix=".json", dir=str(self.root))
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            self._root()
            if target.is_symlink():
                raise ValueError("report destination must not redirect")
            self._access_guard(target)
            os.replace(str(temporary), str(target))
            self._access_guard(target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return digest

    def get(self, report_id):
        if not isinstance(report_id, str) or not re.fullmatch("[0-9a-f]{64}", report_id):
            raise ValueError("invalid analysis report id")
        self._root()
        path = self.root / (report_id + ".json")
        self._access_guard(path)
        if not path.exists() and not path.is_symlink():
            raise FileNotFoundError("analysis report not found")
        report = json.loads(_read_file(path, MAX_REPORT_BYTES, missing_code="ANALYSIS_REPORT_MISSING"))
        self._access_guard(path)
        if self._verify(report) != report_id:
            raise ValueError("report filename and content identity differ")
        return report
