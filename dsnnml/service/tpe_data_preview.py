"""Owned bounded data observation; never register, train or authorize dispatch."""

import copy
import hashlib
import json
import re
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown, run_owned_preview
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.tpe_admission import _inspect_data, preview, preview_multi
from dsnnml.service.tpe_data_access import authorize_order_data, normalize_data_roots
from dsnnml.service.tpe_manager import _dependency_versions
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    SEEDED_CONTRACT,
    prepare_multi_tpe_order,
    prepare_seeded_tpe_order,
)

_SLOT = threading.BoundedSemaphore(1)
_FENCED = threading.Event()
MAX_REQUEST = 2 * 1024 * 1024


class TPEPreviewBusy(ValueError):
    """The local observation slot is occupied; not invalid training data."""


class TPEPreviewTimeout(TimeoutError):
    """Timeout with a returned owned-tree stop receipt, not an IO timeout."""


def inspect_isolated(manager, order, *, timeout_seconds=30, cancellation_token=None, allowed_roots=None,
                     _seeded=False, _multi=False):
    """One local owned worker; observation is not a persistent data lease."""
    if type(_seeded) is not bool or type(_multi) is not bool or (_seeded and _multi):
        raise ValueError("TPE data preview contract modes are exclusive booleans")
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 45:
        raise ValueError("TPE data preview timeout must be within 45 seconds")
    owned = copy.deepcopy(order)
    configuration = (preview_multi(manager, owned) if _multi else
                     preview(manager, owned, _seeded=True) if _seeded else preview(manager, owned))
    roots = None if allowed_roots is None else normalize_data_roots(allowed_roots)
    if roots is not None:
        authorize_order_data(owned, roots)
    request = json.dumps({"order": owned, "workspace": str(manager.jobs_dir), "nonce": uuid.uuid4().hex,
                         "runtime_versions": configuration["runtime_versions"], "allowed_roots": roots,
                         "contract": MULTI_CONTRACT if _multi else SEEDED_CONTRACT if _seeded else CONTRACT},
                         sort_keys=True, allow_nan=False).encode("utf-8")
    if len(request) > MAX_REQUEST:
        raise ValueError("TPE data preview request too large")
    if not _SLOT.acquire(blocking=False):
        raise TPEPreviewBusy("TPE data preview busy")
    try:
        if _FENCED.is_set():
            raise PreviewOwnershipUnknown("TPE data preview fenced after unknown process exit")
        with tempfile.TemporaryDirectory(prefix="dsnnml-tpe-data-preview-") as directory:
            output = Path(directory) / "report.json"
            try:
                stopped = run_owned_preview(
                    [sys.executable, "-B", "-m", "dsnnml.service.tpe_data_preview", str(output)],
                    request=request, timeout=timeout_seconds, cancellation_token=cancellation_token)
            except CancellationRequested:
                raise
            except BaseException:
                _FENCED.set()
                raise
            if stopped.get("canceled"):
                raise CancellationRequested(cancellation_token.reason, "tpe_data_preview_stopped")
            if stopped["timed_out"]:
                raise TPEPreviewTimeout("TPE data preview timed out")
            if stopped["tree"]["exitcode"] != 0:
                raise ValueError("TPE data preview rejected input or failed")
            result = json.loads(_read(output, 16384), object_pairs_hook=_object)
        if (not isinstance(result, dict) or set(result) != {"request_sha256", "data", "runtime_versions"}
                or result["request_sha256"] != hashlib.sha256(request).hexdigest()
                or result["runtime_versions"] != configuration["runtime_versions"]):
            raise ValueError("TPE preview report binding differs")
        data = result["data"]
        if (not isinstance(data, dict) or set(data) != {"data_validation", "dataset_sha256", "split_rows",
                "input_channels", "output_variables", "spatial_shape", "data_identity_reserved"}
                or data["data_validation"] != "observed_valid" or data["data_identity_reserved"] is not False
                or not isinstance(data["dataset_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", data["dataset_sha256"])
                or not isinstance(data["split_rows"], dict) or set(data["split_rows"]) != {"train", "validation", "test"}
                or not isinstance(data["spatial_shape"], list) or not 1 <= len(data["spatial_shape"]) <= 3
                or any(type(value) is not int or value <= 0 for value in
                       [*data["split_rows"].values(), data["input_channels"], data["output_variables"], *data["spatial_shape"]])):
            raise ValueError("TPE preview report fields invalid")
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_data_preview_before_result")
        return {**configuration, **data, "inspection_mode": "owned_process", "process_observation": stopped,
                "writes_performed": True, "write_scope": "temporary_report_only", "persistent_state_modified": False}
    finally:
        _SLOT.release()


def main():
    raw = sys.stdin.buffer.read(MAX_REQUEST + 1)
    if not raw or len(raw) > MAX_REQUEST:
        raise ValueError("TPE data preview request bounds")
    request = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(request, dict) or set(request) != {"order", "workspace", "nonce", "runtime_versions", "allowed_roots", "contract"}:
        raise ValueError("TPE data preview request fields")
    if request["contract"] not in {CONTRACT, SEEDED_CONTRACT, MULTI_CONTRACT}:
        raise ValueError("TPE data preview contract unsupported")
    versions = _dependency_versions()
    if versions != request["runtime_versions"]:
        raise ValueError("TPE preview dependency versions differ from parent observation")
    if request["allowed_roots"] is not None:
        authorize_order_data(request["order"], request["allowed_roots"])
    compiler = {SEEDED_CONTRACT: prepare_seeded_tpe_order, MULTI_CONTRACT: prepare_multi_tpe_order}.get(
        request["contract"])
    data = (_inspect_data(request["order"], request["workspace"], _compiler=compiler)
            if compiler is not None else _inspect_data(request["order"], request["workspace"]))
    result = {"request_sha256": hashlib.sha256(raw).hexdigest(),
              "runtime_versions": versions,
              "data": data}
    Path(sys.argv[1]).write_text(json.dumps(result, sort_keys=True, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
