"""Synthetic fixed policy inference in an owned child; no training or registry."""

import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
import onnx
import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import cnn_control_preview as preview
from dsnnml.service.cnn_control_plan import (
    CNNControlPlan,
    ControlPlanError,
    plan_cnn_control,
    read_control_plan,
)
from tests.service.test_cnn_control_plan import fixture
from tests.training.test_control_policy import model

pytestmark = pytest.mark.skipif(os.name != "nt", reason="owned Windows preview")


def source(fault=None):
    context, config, ref = fixture()
    value = model()
    metadata = {item.key: item.value for item in value.metadata_props}
    metadata.update(policy_id=ref["policy_id"], policy_version=ref["policy_version"],
        target_architecture_sha256=ref["architecture_sha256"], initial_control_sha256=ref["initial_sha256"])
    onnx.helper.set_model_props(value, metadata)
    if fault == "external":
        value.graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
    elif fault == "operator":
        value.graph.node[0].op_type = "Loop"
    elif fault == "action":
        value.graph.initializer[1].CopyFrom(onnx.numpy_helper.from_array(np.array([.2], dtype=np.float32), "b"))
    raw = b"not onnx" if fault == "malformed" else value.SerializeToString()
    ref["policy_sha256"] = hashlib.sha256(raw).hexdigest()
    return raw, plan_cnn_control(context, config, ref, budget_id="budget")


def test_actual_child_checks_policy_and_probes_one_observation(monkeypatch):
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    def forbidden(*args, **kwargs):
        pytest.fail("policy must not load in the parent service process")
    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", forbidden)
    raw, plan = source()
    report = preview.preview_cnn_control_policy(raw, plan)
    assert report["proposed_lr"] == pytest.approx(.02)
    assert report["plan_sha256"] == plan.sha256
    assert report["qualified"] is False and report["training_ready"] is False
    assert report["observation_kind"] == "synthetic_first_boundary"


@pytest.mark.parametrize("fault", ["malformed", "external", "operator", "action"])
def test_actual_child_rejects_invalid_models(fault):
    raw, plan = source(fault)
    with pytest.raises(preview.ControlPreviewError, match="policy_probe_failed"):
        preview.preview_cnn_control_policy(raw, plan)


@pytest.mark.parametrize("timeout", [True, 0, 31, float("nan"), 1.5])
def test_invalid_timeout_never_spawns(monkeypatch, timeout):
    raw, plan = source()
    monkeypatch.setattr(preview, "run_owned_preview", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(preview.ControlPreviewError, match="invalid_preview_timeout"):
        preview.preview_cnn_control_policy(raw, plan, timeout_seconds=timeout)


def test_bytes_mismatch_and_busy_never_spawn(monkeypatch):
    raw, plan = source()
    monkeypatch.setattr(preview, "run_owned_preview", lambda *a, **k: pytest.fail("must not spawn"))
    for wrong in (raw + b"x", b"", b"x" * (1024 * 1024 + 1), bytearray(raw)):
        with pytest.raises(preview.ControlPreviewError, match="policy_bytes_mismatch"):
            preview.preview_cnn_control_policy(wrong, plan)
    assert preview._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(preview.ControlPreviewError, match="preview_busy"):
            preview.preview_cnn_control_policy(raw, plan)
    finally:
        preview._SLOT.release()


@pytest.mark.parametrize("fault", ["timeout", "exit", "missing", "malformed", "oversize", "identity", "qualified", "nan"])
def test_supervision_or_report_failure_cannot_pass(monkeypatch, fault):
    raw, plan = source()
    def child(command, *, request, timeout):
        if fault not in ("timeout", "exit", "missing"):
            result = {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
                "policy_sha256": hashlib.sha256(raw).hexdigest(), "request_sha256": hashlib.sha256(request).hexdigest(),
                "qualified": False, "training_ready": False, "observation_kind": "synthetic_first_boundary",
                "proposed_lr": .02}
            if fault == "identity":
                result["request_sha256"] = "b" * 64
            elif fault == "qualified":
                result["qualified"] = True
            elif fault == "nan":
                result["proposed_lr"] = float("nan")
            encoded = b"{" if fault == "malformed" else b"x" * 4097 if fault == "oversize" else json.dumps(result).encode()
            Path(command[-1]).write_bytes(encoded)
        return {"timed_out": fault == "timeout", "tree": {"exitcode": 1 if fault == "exit" else 0}}
    monkeypatch.setattr(preview, "run_owned_preview", child)
    code = "preview_timeout" if fault == "timeout" else "policy_probe_failed" if fault == "exit" else "invalid_preview_report"
    with pytest.raises(preview.ControlPreviewError, match=code):
        preview.preview_cnn_control_policy(raw, plan)
    assert preview._SLOT.acquire(blocking=False)
    preview._SLOT.release()


def test_unknown_exit_fences_subsequent_previews(monkeypatch):
    monkeypatch.setattr(preview, "_FENCED", threading.Event())
    raw, plan = source()
    calls = []
    def unknown(*args, **kwargs):
        calls.append(1)
        raise preview.PreviewOwnershipUnknown("injected")
    monkeypatch.setattr(preview, "run_owned_preview", unknown)
    with pytest.raises(preview.PreviewOwnershipUnknown, match="injected"):
        preview.preview_cnn_control_policy(raw, plan)
    with pytest.raises(preview.PreviewOwnershipUnknown, match="fenced"):
        preview.preview_cnn_control_policy(raw, plan)
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["digest", "duplicate", "contract", "initial", "parameters", "extra"])
def test_serialized_plan_is_revalidated_not_just_hashed(fault):
    _, plan = source()
    assert read_control_plan(plan)["contract"] == "cnn-control-readonly-plan-v1"
    value = json.loads(plan.canonical_json)
    if fault == "contract":
        value["contract"] = "forged"
    elif fault == "initial":
        value["initial"]["stopped"] = True
    elif fault == "parameters":
        value["parameters"]["kernel_size"] = 2
    elif fault == "extra":
        value["qualified"] = True
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    if fault == "duplicate":
        raw = raw[:-1] + ',"budget_id":"budget"}'
    digest = "c" * 64 if fault == "digest" else hashlib.sha256(raw.encode()).hexdigest()
    with pytest.raises(ControlPlanError):
        read_control_plan(CNNControlPlan(raw, digest))


def test_canceled_before_spawn_does_not_fence_or_launch(monkeypatch):
    raw, plan = source()
    token = CancellationToken()
    token.request("user canceled")
    monkeypatch.setattr(preview, "_FENCED", threading.Event())
    monkeypatch.setattr(preview, "run_owned_preview", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(CancellationRequested):
        preview.preview_cnn_control_policy(raw, plan, cancellation_token=token)
    assert not preview._FENCED.is_set()


def test_owned_cancellation_discards_result_without_fencing(monkeypatch):
    raw, plan = source()
    token = CancellationToken()
    monkeypatch.setattr(preview, "_FENCED", threading.Event())
    def stopped(command, **kwargs):
        assert kwargs["cancellation_token"] is token
        token.request("during probe")
        return {"canceled": True, "timed_out": False, "tree": {"exitcode": 1}}
    monkeypatch.setattr(preview, "run_owned_preview", stopped)
    with pytest.raises(CancellationRequested, match="control_preview_stopped"):
        preview.preview_cnn_control_policy(raw, plan, cancellation_token=token)
    assert not preview._FENCED.is_set()
    assert preview._SLOT.acquire(blocking=False)
    preview._SLOT.release()


def test_cancel_before_result_discards_valid_report(monkeypatch):
    raw, plan = source()
    token = CancellationToken()
    def child(command, *, request, **kwargs):
        report = {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
            "policy_sha256": hashlib.sha256(raw).hexdigest(), "request_sha256": hashlib.sha256(request).hexdigest(),
            "qualified": False, "training_ready": False, "observation_kind": "synthetic_first_boundary",
            "proposed_lr": .02}
        Path(command[-1]).write_text(json.dumps(report))
        return {"canceled": False, "timed_out": False, "tree": {"exitcode": 0}}
    reader = preview._read
    def cancel_after_read(*args):
        result = reader(*args)
        token.request("after report")
        return result
    monkeypatch.setattr(preview, "run_owned_preview", child)
    monkeypatch.setattr(preview, "_read", cancel_after_read)
    with pytest.raises(CancellationRequested, match="control_preview_before_result"):
        preview.preview_cnn_control_policy(raw, plan, cancellation_token=token)


def test_actual_probe_cancellation_after_process_assignment(monkeypatch):
    from dsnnml.service import anomaly_preview_process as supervision

    raw, plan = source()
    token = CancellationToken()
    assign = supervision.create_windows_job
    def cancel_after_assignment(process):
        result = assign(process)
        if result[0] is not None:
            token.request("after actual assignment")
        return result
    monkeypatch.setattr(supervision, "create_windows_job", cancel_after_assignment)
    monkeypatch.setattr(preview, "_FENCED", threading.Event())
    with pytest.raises(CancellationRequested, match="control_preview_stopped"):
        preview.preview_cnn_control_policy(raw, plan, cancellation_token=token)
    assert token.is_requested and not preview._FENCED.is_set()


def test_persistent_owner_contention_does_not_fence_this_process(tmp_path, monkeypatch):
    raw, plan = source()
    monkeypatch.setattr(preview, "_FENCED", threading.Event())
    def busy(*args, **kwargs):
        raise preview.ControlPreviewBusy("other supervisor")
    monkeypatch.setattr(preview, "run_persistent_control_preview", busy)
    with pytest.raises(preview.ControlPreviewBusy):
        preview.preview_cnn_control_policy(raw, plan, ownership_root=tmp_path)
    assert not preview._FENCED.is_set()
