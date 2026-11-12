"""Bounded Windows child-process compatibility probe, NOT qualification.

No Run, optimizer, database, source-path input, or registration. OS process
ownership/timeout are enforced, but process separation is not an OS security
sandbox or hard memory quota. One synthetic observation proves no utility.
"""

import base64
import hashlib
import json
import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown, run_owned_preview
from dsnnml.service.cnn_control_plan import CNNControlPlan, read_control_plan
from dsnnml.service.cnn_control_preview_owner import (
    ControlPreviewBusy,
    run_persistent_control_preview,
)
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.training.parameter_control import _real

MAX_POLICY_BYTES = 1024 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_REPORT_BYTES = 4096
_SLOT = threading.BoundedSemaphore(1)
_FENCED = threading.Event()


class ControlPreviewError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def preview_cnn_control_policy(raw, plan, *, timeout_seconds=20, cancellation_token=None, ownership_root=None):
    """Verify fixed bytes in an owned child; never bless client qualification.

    No caller-supplied executable, path, observation or timeout above 30 seconds.
    Windows-only until equivalent owned-tree evidence is implemented elsewhere.
    """
    if os.name != "nt":
        raise ControlPreviewError("preview_platform_unsupported")
    if _FENCED.is_set():
        raise PreviewOwnershipUnknown("control preview fenced after unknown process exit")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 30:
        raise ControlPreviewError("invalid_preview_timeout")
    if cancellation_token is not None:
        if not isinstance(cancellation_token, CancellationToken):
            raise ControlPreviewError("invalid_preview_cancellation")
        cancellation_token.raise_if_requested("control_preview_before_spawn")
    value = read_control_plan(plan)
    ref = value["policy_reference"]
    if (type(raw) is not bytes or not 0 < len(raw) <= MAX_POLICY_BYTES
            or hashlib.sha256(raw).hexdigest() != ref["policy_sha256"]):
        raise ControlPreviewError("policy_bytes_mismatch")
    request = json.dumps({"plan": plan.canonical_json, "plan_sha256": plan.sha256,
                          "policy": base64.b64encode(raw).decode("ascii"), "nonce": uuid.uuid4().hex},
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(request) > MAX_REQUEST_BYTES:
        raise ControlPreviewError("preview_request_too_large")
    if not _SLOT.acquire(blocking=False):
        raise ControlPreviewError("preview_busy")
    try:
        if _FENCED.is_set():
            raise PreviewOwnershipUnknown("control preview fenced after unknown process exit")
        with tempfile.TemporaryDirectory(prefix="dsnnml-control-preview-") as directory:
            output = Path(directory) / "report.json"
            try:
                options = {} if cancellation_token is None else {"cancellation_token": cancellation_token}
                command = [sys.executable, "-B", "-m", "dsnnml.service.cnn_control_preview", str(output)]
                if ownership_root is None:
                    stopped = run_owned_preview(command, request=request, timeout=timeout_seconds, **options)
                else:
                    stopped = run_persistent_control_preview(ownership_root, command,
                        request=request, timeout=timeout_seconds, **options)
            except CancellationRequested:
                # The supervisor raises this only before spawn; cancellation
                # after spawn returns owned-tree exit evidence instead.
                raise
            except ControlPreviewBusy:
                raise  # Contention is not unknown ownership of our own child.
            except BaseException:
                _FENCED.set()
                raise
            if cancellation_token is not None:
                if type(stopped.get("canceled")) is not bool:
                    raise ControlPreviewError("invalid_preview_report")
                if stopped.get("canceled") is True:
                    raise CancellationRequested(cancellation_token.reason, "control_preview_stopped")
                cancellation_token.raise_if_requested("control_preview_after_exit")
            if stopped["timed_out"]:
                raise ControlPreviewError("preview_timeout")
            if stopped["tree"]["exitcode"] != 0:
                raise ControlPreviewError("policy_probe_failed")
            result = json.loads(_read(output, MAX_REPORT_BYTES), object_pairs_hook=_object)
        expected = {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
                    "request_sha256": hashlib.sha256(request).hexdigest(), "policy_sha256": ref["policy_sha256"],
                    "training_ready": False, "qualified": False, "observation_kind": "synthetic_first_boundary"}
        if (type(result) is not dict or result.keys() != expected.keys() | {"proposed_lr"}
                or any(type(result[key]) is not type(item) or result[key] != item for key, item in expected.items())
                or not _real(result["proposed_lr"])
                or not value["initial"]["minimum"] <= result["proposed_lr"] <= value["initial"]["maximum"]):
            raise ControlPreviewError("invalid_preview_report")
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("control_preview_before_result")
        return result
    except PreviewOwnershipUnknown:
        # Do not downgrade an unproven process exit into an ordinary invalid
        # model, or let a later registry interpret it as a reusable receipt.
        raise
    except (ControlPreviewError, ControlPreviewBusy):
        raise
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise ControlPreviewError("invalid_preview_report") from error
    finally:
        _SLOT.release()


def main():
    # Parent establishes process-tree ownership before releasing these bytes.
    request_bytes = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if not request_bytes or len(request_bytes) > MAX_REQUEST_BYTES:
        raise ValueError("request bounds")
    request = json.loads(request_bytes, object_pairs_hook=_object)
    if type(request) is not dict or request.keys() != {"plan", "plan_sha256", "policy", "nonce"}:
        raise ValueError("request fields")
    plan = CNNControlPlan(request["plan"], request["plan_sha256"])
    value = read_control_plan(plan)
    ref = value["policy_reference"]
    raw = base64.b64decode(request["policy"], validate=True)
    if not 0 < len(raw) <= MAX_POLICY_BYTES:
        raise ValueError("policy bounds")

    from dsnnml.training.control_observation import build_control_observation
    from dsnnml.training.control_policy import FixedLearningRatePolicy
    from dsnnml.training.parameter_control import LearningRateControl

    initial = LearningRateControl(**value["initial"])
    # These labels satisfy the loader's bookkeeping schema only. No Run or
    # candidate exists; this identity is never returned as execution authority.
    identity = {"run_id": "readonly-probe", "node_id": "readonly-probe", "candidate_id": "readonly-probe",
                **{key: ref[key] for key in ("policy_id", "policy_version", "policy_sha256")}}
    policy = FixedLearningRatePolicy(raw, identity, target_component=ref["target_component"],
                                    target_architecture_sha256=ref["architecture_sha256"], initial_control=initial)
    epoch = initial.warmup + initial.interval
    rows = [{"epoch": epoch - 1, "train_mse": 1., "validation_mse": 1.},
            {"epoch": epoch, "train_mse": .9, "validation_mse": .9}]
    observation = build_control_observation(initial, rows, gradient_l2_before_clip=1.,
        elapsed_seconds=0., total_seconds=1., run_status="running")
    proposed = policy(observation)
    if not _real(proposed) or not initial.minimum <= proposed <= initial.maximum:
        raise ValueError("synthetic action out of bounds")
    report = {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
              "request_sha256": hashlib.sha256(request_bytes).hexdigest(), "policy_sha256": ref["policy_sha256"],
              "training_ready": False, "qualified": False, "observation_kind": "synthetic_first_boundary",
              "proposed_lr": proposed}
    encoded = json.dumps(report, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_REPORT_BYTES:
        raise ValueError("report bounds")
    with Path(sys.argv[1]).open("xb") as stream:
        stream.write(encoded)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Detailed parser diagnostics are not returned across the trust seam.
        sys.exit(1)
