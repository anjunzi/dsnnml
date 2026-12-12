"""Existing node delivery is rechecked read-only against pinned source files."""

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.service.rbf_execution import execute_rbf_lifter

ROOT = Path(__file__).resolve().parents[2]


def produced(root, *, channels=1):
    source = root / "source.npz"
    shutil.copyfile(ROOT / "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz", source)
    if channels == 2:
        with np.load(source, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        for key in ("fit_samples", "validation_source_values", "validation_target_values"):
            arrays[key] = np.stack((arrays[key], arrays[key] * 1e-6), axis=-1)
        np.savez_compressed(source, **arrays)
    ref = ArtifactRef.from_local_file("synthetic-rbf", source, kind="dataset", format="npz",
                                     metadata={"contract_id": "rbf-interpolation-v1"})
    context = NodeExecutionContext(component="RBFLifter", node_id="lifter", stage_id="fit",
        inputs={"interpolation_data": ref}, execution_fingerprint="a" * 64,
        runtime=NodeRuntimeResources.from_local_workspace("synthetic-run", root),
        payload={"parameters": {"c": .3, "ridge": 1e-6, "field_variables": []}})
    result = execute_rbf_lifter(context)
    kinds = {"checkpoint": ("checkpoint", "pt"), "model": ("model", "onnx"),
             "report": ("report", "json"), "base_card": ("report", "json")}
    artifacts = {key: ArtifactRef.from_local_file(key, result.artifacts[key],
                    kind=kind, format=format_name).to_dict() for key, (kind, format_name) in kinds.items()}
    return dict(source=ref.to_dict(), artifacts=artifacts, parameters=context.parameters,
                node_id="lifter", execution_fingerprint="a" * 64, run_id="synthetic-run")


def file_bytes(body):
    return {ref["uri"]: hashlib.sha256(ArtifactRef.from_value(ref).local_path().read_bytes()).hexdigest()
            for ref in [body["source"], *body["artifacts"].values()]}


def test_isolated_batch_verifies_each_original_body_and_preserves_sources(tmp_path):
    from dsnnml.service.pod_projection_worker import verify_rbf_batch_isolated

    bodies = []
    for name in ("first", "second"):
        root = tmp_path / name
        root.mkdir()
        bodies.append(produced(root))
    before = [file_bytes(body) for body in bodies]
    reports = verify_rbf_batch_isolated(bodies)
    assert len(reports) == 2 and reports[0]["request_sha256"] != reports[1]["request_sha256"]
    assert all(report["recovery_authorized"] is False and report["evaluation_verified"] is True for report in reports)
    assert [file_bytes(body) for body in bodies] == before


@pytest.mark.parametrize("fault", ["reordered", "missing", "grant", "late_source", "timeout"])
def test_batch_cannot_reorder_omit_authorize_or_reuse_changed_evidence(tmp_path, monkeypatch, fault):
    from dsnnml.service import pod_projection_worker as worker

    bodies = []
    for name in ("first", "second"):
        root = tmp_path / name
        root.mkdir()
        bodies.append(produced(root))
    original = worker.subprocess.run
    source = ArtifactRef.from_value(bodies[0]["source"]).local_path()
    before = source.read_bytes()

    def damaged(command, **kwargs):
        assert kwargs["timeout"] == 30 and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        outcome = original(command, **kwargs)
        assert outcome.returncode == 0
        path = Path(command[-1]) / "report.json"
        report = json.loads(path.read_text("utf-8"))
        if fault == "reordered":
            report["reports"].reverse()
        elif fault == "missing":
            report["reports"].pop()
        elif fault == "grant":
            report["reports"][1]["recovery_authorized"] = True
        else:
            source.write_bytes(before + b"synthetic late mutation")
        path.write_text(json.dumps(report), encoding="utf-8")
        return outcome

    try:
        with monkeypatch.context() as patch:
            patch.setattr(worker.subprocess, "run", damaged)
            with pytest.raises(worker.ProjectionEvaluationError):
                worker.verify_rbf_batch_isolated(bodies)
    finally:
        source.write_bytes(before)
    assert len(worker.verify_rbf_batch_isolated(bodies)) == 2  # Slot released.


def test_completed_delivery_matches_pinned_source_without_refitting(tmp_path, monkeypatch):
    from dsnnml.service.rbf_artifact_validation import inspect_artifacts

    body = produced(tmp_path)
    before = file_bytes(body)
    from dsnnml.models.reduction.rbf import RBFLifter

    def forbidden(*args, **kwargs):
        raise AssertionError("artifact checking must not fit or solve")

    monkeypatch.setattr(RBFLifter, "fit", forbidden)
    monkeypatch.setattr(torch.linalg, "solve", forbidden)
    report = inspect_artifacts(body)
    assert report["fit_state_verified"] is report["evaluation_verified"] is True
    assert report["onnx_verified"] is report["card_verified"] is True
    assert report["training_performed"] is report["recovery_authorized"] is False
    assert file_bytes(body) == before


def test_two_channel_evaluation_and_onnx_batches_match_saved_operator(tmp_path):
    import onnxruntime as ort

    from dsnnml.service.rbf_artifact_validation import inspect_artifacts

    body = produced(tmp_path, channels=2)
    checked = inspect_artifacts(body)
    assert checked["evaluation_verified"] is True
    state = torch.load(ArtifactRef.from_value(body["artifacts"]["checkpoint"]).local_path(), weights_only=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ArtifactRef.from_value(body["artifacts"]["model"]).local_path()),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    for batch in (1, 2, 4):
        values = np.arange(batch * 9, dtype=np.float32).reshape(batch, 9) / 10
        actual = session.run(None, {"source_values": values})[0]
        expected = (torch.from_numpy(values) @ state["state_dict"]["lift_operator"].T).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    report = json.loads(ArtifactRef.from_value(body["artifacts"]["report"]).local_path().read_text("utf-8"))
    assert set(report["validation"]["per_variable"]) == {"field_1", "field_2"}


@pytest.mark.parametrize("fault", ["claim_recovery", "numeric_bool", "budget_bool", "request_identity",
                                   "source_identity", "changed_source", "changed_checkpoint"])
def test_parent_revalidates_worker_identity_and_final_source_bytes(tmp_path, fault):
    from dsnnml.service.rbf_artifact_validation import inspect_artifacts, verify_worker_report

    body = produced(tmp_path)
    checked = inspect_artifacts(body)
    if fault == "claim_recovery":
        checked["recovery_authorized"] = True
    elif fault == "numeric_bool":
        checked["onnx_verified"] = 1
    elif fault == "budget_bool":
        checked["work_units"] = True
    elif fault == "request_identity":
        checked["request_sha256"] = "b" * 64
    elif fault == "source_identity":
        checked["source"]["version"] = "other"
    else:
        ref = body["source"] if fault == "changed_source" else body["artifacts"]["checkpoint"]
        path = ArtifactRef.from_value(ref).local_path()
        path.write_bytes(path.read_bytes() + b"synthetic mutation after observation")
    with pytest.raises(ValueError):
        verify_worker_report(body, checked)


def test_derived_kernel_budget_rejected_before_model_allocation(tmp_path):
    from dsnnml.service.rbf_artifact_validation import load_inputs

    # Tiny target/validation, but source-source kernel would have 1e8 entries.
    path = tmp_path / "oversized-kernel.npz"
    np.savez_compressed(path, source_coords=np.zeros((10000, 1), np.float32),
        target_coords=np.zeros((1, 1), np.float32), fit_samples=np.zeros((2, 10000), np.float32),
        validation_source_values=np.zeros((1, 10000), np.float32),
        validation_target_values=np.zeros((1, 1), np.float32))
    ref = ArtifactRef.from_local_file("oversized", path, kind="dataset", format="npz",
                                     metadata={"contract_id": "rbf-interpolation-v1"})
    with pytest.raises(ValueError, match="budget"):
        load_inputs(ref.to_dict())


def resign(body, key, raw):
    ref = ArtifactRef.from_value(body["artifacts"][key])
    path = ref.local_path()
    path.write_bytes(raw)
    body["artifacts"][key] = ArtifactRef.from_local_file(ref.artifact_id, path,
        kind=ref.kind, format=ref.format, version=ref.version, metadata=ref.metadata).to_dict()


@pytest.mark.parametrize("fault", ["checkpoint_identity", "checkpoint_dtype", "operator", "config_bool",
    "report_metrics", "report_validity", "report_source", "report_count", "card_metrics", "card_run",
    "card_training", "card_normalization", "card_path", "onnx_weight", "onnx_batch", "onnx_width",
    "onnx_external", "onnx_extra_node", "source_version", "request_fingerprint"])
def test_resigned_artifacts_must_agree_with_original_inputs(tmp_path, fault):
    from dsnnml.service.rbf_artifact_validation import inspect_artifacts

    body = produced(tmp_path)
    if fault.startswith("checkpoint") or fault in {"operator", "config_bool"}:
        key = "checkpoint"
        state = torch.load(ArtifactRef.from_value(body["artifacts"][key]).local_path(), weights_only=True)
        if fault == "checkpoint_identity":
            state["execution_fingerprint"] = "b" * 64
        elif fault == "checkpoint_dtype":
            state["state_dict"]["lift_operator"] = state["state_dict"]["lift_operator"].double()
        elif fault == "operator":
            state["state_dict"]["lift_operator"][0, 0] += 1
        else:
            state["config"]["coord_dim"] = True
        stream = io.BytesIO()
        torch.save(state, stream)
        resign(body, key, stream.getvalue())
    elif fault.startswith(("report_", "card_")):
        key = "report" if fault.startswith("report_") else "base_card"
        value = json.loads(ArtifactRef.from_value(body["artifacts"][key]).local_path().read_text("utf-8"))
        if fault == "report_metrics":
            value["validation"]["per_variable"]["field_1"]["rmse"] *= 2
        elif fault == "report_validity":
            value["validation"]["metric_validity"] = {}
        elif fault == "report_source":
            value["source_artifact"]["artifact_id"] = "other"
        elif fault == "report_count":
            value["validation"]["samples"] = True
        elif fault == "card_metrics":
            value["evaluation"]["diagnostics"]["raw_aggregate"]["rmse"] *= 2
        elif fault == "card_run":
            value["job_id"] = "other"
        elif fault == "card_training":
            value["training"]["fit_samples"] += 1
        elif fault == "card_normalization":
            value["normalization"]["applied"] = True
        else:
            value["artifacts"]["checkpoint"] = "other.pt"
        resign(body, key, json.dumps(value).encode())
    elif fault.startswith("onnx_"):
        model = onnx.load(str(ArtifactRef.from_value(body["artifacts"]["model"]).local_path()))
        if fault == "onnx_weight":
            weight = onnx.numpy_helper.to_array(model.graph.initializer[0]).copy()
            weight[0, 0] += 1
            model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(weight, model.graph.initializer[0].name))
        elif fault == "onnx_batch":
            model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
        elif fault == "onnx_width":
            model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1
        elif fault == "onnx_external":
            model.graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
            item = model.graph.initializer[0].external_data.add()
            item.key, item.value = "location", "forbidden.bin"
        else:
            model.graph.node.append(onnx.helper.make_node("Identity", ["dense_values"], ["other"]))
        resign(body, "model", model.SerializeToString())
    elif fault == "source_version":
        body["source"]["version"] = "other"
    else:
        body["execution_fingerprint"] = "b" * 64
    before = file_bytes(body)
    with pytest.raises(ValueError):
        inspect_artifacts(body)
    assert file_bytes(body) == before


@pytest.mark.parametrize("fault", ["duplicate", "object", "huge_header", "truncated", "extra", "nan"])
def test_npz_reader_refuses_bad_members_before_numeric_use(tmp_path, fault):
    from dsnnml.service.rbf_artifact_validation import load_inputs

    original = ROOT / "sample_data/minimal_rbf_reconstruction/rbf_reconstruction_minimal.npz"
    with zipfile.ZipFile(original) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    name = "source_coords.npy"
    if fault in {"object", "nan"}:
        if fault == "object":
            array = np.array([[object()]], dtype=object)
        else:
            # Preserve shape so a failed finite-value gate cannot hide behind
            # an unrelated source-count or coordinate-dimension rejection.
            array = np.load(io.BytesIO(entries[name]), allow_pickle=False).copy()
            array.flat[0] = np.nan
        stream = io.BytesIO()
        np.save(stream, array)
        entries[name] = stream.getvalue()
    elif fault == "huge_header":
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(stream, {"descr": "<f4", "fortran_order": False, "shape": (2**40, 3)})
        entries[name] = stream.getvalue()
    elif fault == "truncated":
        entries[name] = entries[name][:-4]
    elif fault == "extra":
        entries["extra.npy"] = entries[name]
    path = tmp_path / "bad.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, raw in entries.items():
            archive.writestr(key, raw)
        if fault == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr(name, entries[name])
    ref = ArtifactRef.from_local_file("bad", path, kind="dataset", format="npz",
                                     metadata={"contract_id": "rbf-interpolation-v1"})
    with pytest.raises(ValueError):
        load_inputs(ref.to_dict())


def test_original_http_delivery_checked_in_isolated_cpu_worker(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service import pod_projection_worker as worker
    from dsnnml.service.app import create_app
    from tests.service.test_rbf_execution import _wait

    sample = ROOT / "sample_data/minimal_rbf_reconstruction"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    source = request["data_bindings"]["lifter.interpolation_data"]
    source["uri"] = (sample / "rbf_reconstruction_minimal.npz").as_uri()
    source["metadata"]["contract_id"] = "rbf-interpolation-v1"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = .3
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        accepted = client.post("/production-orders", json=request)
        assert accepted.status_code == 202, accepted.text
        run = accepted.json()["job_id"]
        info = _wait(client, run)
        assert info["status"] == "succeeded", info.get("error")
        stage = client.get(f"/jobs/{run}/stages").json()[0]
    locations = {"model": ("onnx/blackbox_step.onnx", "model", "onnx"),
                 "checkpoint": ("rbf/rbf_lifter.pt", "checkpoint", "pt"),
                 "report": ("rbf/report.json", "report", "json"), "base_card": ("rbf/card.json", "report", "json")}
    body = dict(source=source, parameters=request["recipe_snapshot"]["nodes"][0]["parameters"],
        node_id="lifter", run_id=run, execution_fingerprint=stage["execution_fingerprint"],
        artifacts={key: ArtifactRef.from_local_file(key, jobs / run / path, kind=kind, format=fmt).to_dict()
                   for key, (path, kind, fmt) in locations.items()})
    before = file_bytes(body)
    checked = worker.verify_rbf_isolated(body)
    assert checked["evaluation_verified"] is checked["onnx_verified"] is True
    assert checked["recovery_authorized"] is False
    assert file_bytes(body) == before


def test_boolean_variable_list_not_silently_treated_as_default(tmp_path):
    from dsnnml.service.rbf_artifact_validation import inspect_artifacts

    body = produced(tmp_path)
    body["parameters"]["field_variables"] = False
    state = torch.load(ArtifactRef.from_value(body["artifacts"]["checkpoint"]).local_path(), weights_only=True)
    state["parameters"] = body["parameters"]
    stream = io.BytesIO()
    torch.save(state, stream)
    resign(body, "checkpoint", stream.getvalue())
    report = json.loads(ArtifactRef.from_value(body["artifacts"]["report"]).local_path().read_text("utf-8"))
    report["parameters"] = body["parameters"]
    resign(body, "report", json.dumps(report).encode())
    with pytest.raises(ValueError, match="variable"):
        inspect_artifacts(body)


@pytest.mark.parametrize("fault", ["timeout", "crash", "changed_after_child", "bad_child_report"])
def test_worker_failures_reject_and_release_shared_slot(tmp_path, monkeypatch, fault):
    from dsnnml.service import pod_projection_worker as worker

    body = produced(tmp_path)
    original = worker.subprocess.run
    source = ArtifactRef.from_value(body["source"]).local_path()
    before = source.read_bytes()

    def failed(command, **kwargs):
        assert kwargs["timeout"] == 30 and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if fault == "crash":
            return subprocess.CompletedProcess(command, 1)
        result = original(command, **kwargs)
        assert result.returncode == 0
        if fault == "changed_after_child":
            source.write_bytes(before + b"synthetic mutation")
        else:
            path = Path(command[-1]) / "report.json"
            report = json.loads(path.read_text("utf-8"))
            report["recovery_authorized"] = True
            path.write_text(json.dumps(report), encoding="utf-8")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(worker.subprocess, "run", failed)
        with pytest.raises(worker.ProjectionEvaluationError) as caught:
            worker.verify_rbf_isolated(body)
        assert caught.value.code == "RBF_ARTIFACT_VERIFICATION_" + ("TIMEOUT" if fault == "timeout" else "INVALID")
    if fault == "changed_after_child":
        source.write_bytes(before)  # Only reset this test's synthetic source.
    assert worker.verify_rbf_isolated(body)["recovery_authorized"] is False
