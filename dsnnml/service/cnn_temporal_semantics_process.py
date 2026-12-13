"""Single-slot read-only observation, with a bounded CPU semantic child."""

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from dsnnml.service.cnn_temporal_semantics import CHECKS, PENDING, result
from dsnnml.service.order_repository import ReadOnlyRunRepository

TIMEOUT_SECONDS = 45
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_REPORT_BYTES = 64 * 1024
_SLOT = threading.BoundedSemaphore(1)
_CPU_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def _child_report(request):
    encoded = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_REQUEST_BYTES:
        return result(request["job_id"], "incomplete", "SEMANTICS_FAILED")
    with tempfile.TemporaryDirectory(prefix="dsnnml-cnn-semantics-") as directory:
        source = Path(directory) / "request.json"
        source.write_bytes(encoded)
        output = Path(directory) / "report.json"
        module = "dsnnml.service.cnn_temporal_semantics_process"
        if os.name == "nt" or sys.platform.startswith("linux"):
            if os.name == "nt":
                from dsnnml.service.anomaly_preview_process import run_owned_preview
            else:
                from dsnnml.service.linux_preview_process import (
                    run_linux_preview as run_owned_preview,
                )

            # No Torch import or Run read until owned supervision is ready.
            # Configure only the new child; SDK/service host environment stays
            # untouched. The supervisor covers pipe waits and all descendants.
            bootstrap = ("import os,runpy,sys\n"
                         "if sys.stdin.buffer.read(16) != b'inspect\\n': sys.exit(3)\n"
                         f"os.environ.update({_CPU_ENV!r})\n"
                         "name=sys.argv.pop(1)\nrunpy.run_module(name,run_name='__main__')\n")
            command = [sys.executable, "-B", "-c", bootstrap, module, str(source), str(output)]
            observation = run_owned_preview(command, request=b"inspect\n", timeout=TIMEOUT_SECONDS)
            if observation["timed_out"]:
                raise subprocess.TimeoutExpired(command, TIMEOUT_SECONDS)
            exitcode = observation["tree"]["exitcode"]
        else:
            completed = subprocess.run(
                [sys.executable, "-B", "-m", module, str(source), str(output)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_SECONDS,
                env={**os.environ, **_CPU_ENV}, check=False)
            exitcode = completed.returncode
        if exitcode != 0 or not output.is_file():
            return result(request["job_id"], "incomplete", "SEMANTICS_FAILED")
        with output.open("rb") as stream:
            raw = stream.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            return result(request["job_id"], "incomplete", "SEMANTICS_FAILED")
        from dsnnml.service.schemas import CnnTemporalSemanticsValidationResult

        decoded = json.loads(raw)
        report = CnnTemporalSemanticsValidationResult.model_validate(decoded).model_dump()
        if report["job_id"] != request["job_id"] or report["pending_checks"] != PENDING:
            raise ValueError("unexpected report binding")
        if report["status"] == "semantics_verified":
            if report["checks"] != CHECKS or report["issues"] or not report["feature_shape"]:
                raise ValueError("incomplete semantic report")
            if any(not isinstance(report[key], str) or not re.fullmatch("[0-9a-f]{64}", report[key])
                   for key in ("source_identity", "dataset_identity", "stage_identity", "model_identity")):
                raise ValueError("missing semantic identities")
            shape = decoded.get("feature_shape")
            if (not isinstance(shape, list) or len(shape) != 2
                    or any(type(value) is not int or value <= 0 for value in shape)
                    or shape[0] * shape[1] * 4 > 64 * 1024 * 1024):
                raise ValueError("invalid feature dimensions")
            if report["source_identity"] != request["expected_source_identity"]:
                raise ValueError("different source identity")
        elif not report["issues"] or report["checks"]:
            raise ValueError("invalid failure report")
        return report


def inspect_run(manager, job_id):
    """Manager resolves authority; public callers supply only the existing Run ID."""
    if not _SLOT.acquire(blocking=False):
        return result(job_id, code="SEMANTICS_BUSY")
    try:
        reader = ReadOnlyRunRepository(manager._orders.db_path)
        record = reader.get_run_with_order(job_id)
        if record is None:
            raise KeyError(job_id)
        info, order = record["run"], record["order"]
        if info.get("status") != "succeeded":
            return result(job_id, code="RUN_NOT_SUCCEEDED")
        from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
        from dsnnml.domain.cnn_temporal_retention import requires_cnn_temporal_retention

        if not requires_cnn_temporal_retention(order.get("recipe_snapshot")):
            return result(job_id, code="UNSUPPORTED_RECIPE")
        graph = normalize_cnn_temporal_recipe(order["recipe_snapshot"])
        source_id = graph["nodes"][0]["parameters"]["source_job_id"]

        def authority():
            # Live non-search Runs may remain in JobManager's execution cache.
            # Approval observations must see committed Run/order pairs instead.
            return json.dumps({"run": reader.get_run_with_order(job_id),
                               "source": reader.get_run_with_order(source_id)},
                              sort_keys=True, ensure_ascii=False, allow_nan=False)

        before = authority()
        if json.loads(before)["run"] != record:
            return result(job_id, "invalid", "SEMANTICS_CHANGED")
        from dsnnml.service.cnn_temporal_artifacts import cnn_temporal_artifact_report

        def source_lookup(source_job_id):
            saved = reader.get_run_with_order(source_job_id)
            return (saved["run"], saved["order"]) if saved is not None else (None, None)

        def file_report():
            # Reuse the unchanged bounded file checker, but never supply the
            # live execution cache as authority for this semantic observation.
            return cnn_temporal_artifact_report(info, order, manager._job_dir(job_id), source_lookup)

        files = file_report()
        if files["status"] != "files_verified":
            return result(job_id, files["status"] if files["status"] in {"invalid", "incomplete"} else "not_checked",
                          "FILES_NOT_VERIFIED")
        report = _child_report({"job_id": job_id, "root": str(manager._job_dir(job_id)),
                                "order": order, "files": files["files"], "device": info.get("device", "cpu"),
                                "expected_source_identity": graph["nodes"][0]["parameters"]["expected_source_identity"]})
        if report["status"] == "semantics_verified":
            after = file_report()
            if after != files or authority() != before:
                return result(job_id, "invalid", "SEMANTICS_CHANGED")
        return report
    except subprocess.TimeoutExpired:
        return result(job_id, "incomplete", "SEMANTICS_TIMEOUT")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, RecursionError, sqlite3.Error):
        return result(job_id, "incomplete", "SEMANTICS_FAILED")
    finally:
        _SLOT.release()


if __name__ == "__main__":
    with Path(sys.argv[1]).open("rb") as stream:
        raw = stream.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        sys.exit(2)
    from dsnnml.service.cnn_temporal_semantics import inspect_existing

    observed = inspect_existing(json.loads(raw))
    Path(sys.argv[2]).write_text(json.dumps(observed, ensure_ascii=False, allow_nan=False), encoding="utf-8")
