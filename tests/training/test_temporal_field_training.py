import io
import zipfile
from dataclasses import replace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.training.temporal_field_artifact import (
    load_temporal_field_model,
    load_temporal_projection,
    save_temporal_field,
    save_temporal_projection,
)
from dsnnml.training.temporal_field_data import load_temporal_field
from dsnnml.training.temporal_field_training import (
    basis_identity,
    evaluate_temporal_field,
    fit_temporal_field,
    prepare_temporal_projection,
    train_temporal_coefficients,
)


def dataset(tmp_path, **kwargs):
    times = np.arange(40, dtype=np.float64) * 0.1
    fields = np.stack([np.sin(times), np.cos(times), times * 0.1], axis=1)[:, :, None].astype(np.float32)
    path = tmp_path / "temporal.npz"
    np.savez(path, times=times, snapshots=fields)
    return load_temporal_field(path, field_variables=["pressure"], point_ids=["a", "b", "c"],
                               sequence_length=3, **kwargs)


def test_train_only_pod_and_test_does_not_affect_selected_model(tmp_path):
    data = dataset(tmp_path)
    first = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=2, batch_size=4)
    changed = np.array(data.snapshots, copy=True)
    changed[data.plans["test"].start:] += 100
    second = fit_temporal_field(replace(data, snapshots=changed), n_modes=2, hidden_dims=[4], epochs=2, batch_size=4)
    assert first.history == second.history
    assert first.best_epoch == second.best_epoch
    assert first.basis_identity == second.basis_identity
    for key, value in first.model.state_dict().items():
        torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
    torch.testing.assert_close(first.model.pod.field_mean,
                               torch.tensor(data.flat_fields[:28].mean(axis=0)))


def test_basis_identity_binds_physical_axes_and_mean(tmp_path):
    data = dataset(tmp_path)
    result = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=1)
    assert basis_identity(result.model.pod, field_variables=["pressure"], point_ids=["b", "a", "c"]) != result.basis_identity
    result.model.pod.field_mean.add_(1)
    assert basis_identity(result.model.pod, field_variables=data.field_variables, point_ids=data.point_ids) != result.basis_identity


def test_physical_history_onnx_dynamic_batch_parity(tmp_path):
    data = dataset(tmp_path)
    result = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=2)
    path = tmp_path / "model.onnx"
    torchscript_export(result.model, torch.zeros(1, 9), str(path), opset_version=17,
                      input_names=["history"], output_names=["next_field"],
                      dynamic_axes={"history": {0: "batch"}, "next_field": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for count in (1, 3):
        histories = np.stack([data.flat_fields[window].reshape(-1) for window, _ in data.plans["test"]][:count])
        with torch.no_grad():
            expected = result.model(torch.tensor(histories)).numpy()
        actual = session.run(None, {"history": histories})[0]
        assert actual.shape == (count, 3)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_cancellation_and_cpu_rng_restoration(tmp_path):
    data = dataset(tmp_path)
    before = torch.get_rng_state().clone()

    def cancel(point):
        if point == "temporal_train_batch":
            raise RuntimeError("requested cancellation")

    with pytest.raises(RuntimeError, match="requested cancellation"):
        fit_temporal_field(data, hidden_dims=[4], check=cancel)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("kwargs", [{"epochs": 0}, {"epochs": True}, {"batch_size": 0},
    {"lr": float("nan")}, {"lr": -1}, {"n_modes": 4}, {"n_modes": True},
    {"hidden_dims": []}, {"dropout": 1}, {"seed": 2**32}, {"device": "meta"}])
def test_invalid_training_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        fit_temporal_field(dataset(tmp_path), **kwargs)


@pytest.mark.parametrize("mutation", ["unexpected", "object", "nan", "overflow", "shape", "integer", "bad_time"])
def test_invalid_dataset(tmp_path, mutation):
    times = np.arange(40, dtype=np.float64)
    fields = np.zeros((40, 3, 1), dtype=np.float64)
    arrays = {"times": times, "snapshots": fields}
    if mutation == "unexpected":
        arrays["extra"] = times
    elif mutation == "object":
        arrays["snapshots"] = fields.astype(object)
    elif mutation == "nan":
        fields[0, 0, 0] = np.nan
    elif mutation == "overflow":
        fields[0, 0, 0] = 1e100
    elif mutation == "shape":
        arrays["snapshots"] = fields.reshape(40, 3)
    elif mutation == "integer":
        arrays["times"] = times.astype(np.int64)
    else:
        times[10] = times[9]
    path = tmp_path / "invalid.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        load_temporal_field(path, field_variables=["p"], point_ids=["a", "b", "c"], sequence_length=3)


def test_false_npy_allocation_rejected_before_materializing(tmp_path):
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False, "shape": (10**9,)})
    path = tmp_path / "oversized.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("times.npy", header.getvalue())
        archive.writestr("snapshots.npy", header.getvalue())
    with pytest.raises(ValueError, match="allocation"):
        load_temporal_field(path, field_variables=["p"], point_ids=["a"], sequence_length=1)


def test_dataset_exposes_readonly_physical_arrays(tmp_path):
    data = dataset(tmp_path)
    assert data.snapshots.dtype == np.float32
    assert not data.snapshots.flags.writeable
    assert not data.times.flags.writeable


def test_test_metrics_match_direct_physical_predictions(tmp_path):
    data = dataset(tmp_path)
    fit = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=1)
    fit.model.train()
    fit.model.network.eval()
    modes = [module.training for module in fit.model.modules()]
    actual = evaluate_temporal_field(fit, data, batch_size=2)
    assert [module.training for module in fit.model.modules()] == modes
    x = np.stack([data.flat_fields[window].reshape(-1) for window, _ in data.plans["test"]])
    y = np.stack([data.flat_fields[target] for _, target in data.plans["test"]]).astype(np.float64)
    with torch.no_grad():
        error = fit.model(torch.tensor(x)).numpy().astype(np.float64) - y
    metrics = actual["per_variable"]["pressure"]
    assert actual["sample_count"] == 3
    assert actual["evaluation_mode"] == "observed_history_one_step"
    assert metrics["mse"] == pytest.approx(np.square(error).mean())
    assert metrics["mae"] == pytest.approx(np.abs(error).mean())
    assert metrics["max_absolute_error"] == pytest.approx(np.abs(error).max())
    last = np.stack([data.flat_fields[window][-1] for window, _ in data.plans["test"]])
    assert metrics["persistence_mse"] == pytest.approx(np.square(last - y).mean())
    assert actual["aggregate_mse"] == pytest.approx(metrics["mse"])


@pytest.mark.parametrize("mutation", ["axes", "interval", "sequence", "basis"])
def test_evaluation_refuses_semantic_mismatch(tmp_path, mutation):
    data = dataset(tmp_path)
    fit = fit_temporal_field(data, hidden_dims=[4], epochs=1)
    if mutation == "axes":
        data = replace(data, point_ids=("b", "a", "c"))
    elif mutation == "interval":
        data = replace(data, times=data.times * 2)
    elif mutation == "sequence":
        data = replace(data, plans={**data.plans, "test": replace(data.plans["test"], sequence_length=2)})
    else:
        fit.model.pod.basis.add_(1)
    with pytest.raises(ValueError):
        evaluate_temporal_field(fit, data)


def test_evaluation_cancellation_preserves_modes(tmp_path):
    data = dataset(tmp_path)
    fit = fit_temporal_field(data, hidden_dims=[4], epochs=1)
    fit.model.train()

    def cancel(point):
        assert point == "temporal_test_batch"
        raise RuntimeError("cancel evaluation")

    with pytest.raises(RuntimeError, match="cancel evaluation"):
        evaluate_temporal_field(fit, data, check=cancel)
    assert all(module.training for module in fit.model.modules())


def test_final_artifact_roundtrip_binds_execution_and_preserves_rng(tmp_path):
    data = dataset(tmp_path)
    fit = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=2)
    before = torch.get_rng_state().clone()
    path = tmp_path / "temporal-final.pt"
    fingerprint = "a" * 64
    digest = save_temporal_field(fit, path, node_id="lstm", execution_fingerprint=fingerprint, data=data)
    restored = load_temporal_field_model(path, sha256=digest, node_id="lstm", execution_fingerprint=fingerprint)
    assert torch.equal(before, torch.get_rng_state())
    assert restored.history == fit.history
    assert restored.best_epoch == fit.best_epoch
    assert restored.basis_identity == fit.basis_identity
    assert evaluate_temporal_field(restored, data) == evaluate_temporal_field(fit, data)
    for name, tensor in fit.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], tensor, rtol=0, atol=0)
    for overrides in ({"sha256": "b" * 64}, {"node_id": "other"}, {"execution_fingerprint": "b" * 64}):
        arguments = dict(sha256=digest, node_id="lstm", execution_fingerprint=fingerprint)
        arguments.update(overrides)
        with pytest.raises(ValueError, match="mismatch"):
            load_temporal_field_model(path, **arguments)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("changed_source", [False, True])
def test_final_artifact_requires_actual_data_without_overwriting(tmp_path, changed_source):
    data = dataset(tmp_path)
    fit = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=1)
    path = tmp_path / "final.pt"
    save_temporal_field(fit, path, node_id="lstm", execution_fingerprint="a" * 64, data=data)
    before = path.read_bytes()
    if changed_source:
        fields = data.snapshots.copy()
        fields[-1] += 1
        data = replace(data, snapshots=fields)
    else:
        data = None
    with pytest.raises(ValueError):
        save_temporal_field(fit, path, node_id="lstm", execution_fingerprint="a" * 64, data=data)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("mutation", ["oversized", "rank", "state", "nonfinite", "best", "schema", "basis", "scale"])
def test_artifact_refuses_invalid_payload(tmp_path, mutation):
    import hashlib

    data = dataset(tmp_path)
    fit = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=1)
    path = tmp_path / "temporal-final.pt"
    save_temporal_field(fit, path, node_id="lstm", execution_fingerprint="a" * 64, data=data)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if mutation == "oversized":
        payload["hidden_dims"] = [10**9]
    elif mutation == "rank":
        payload["n_modes"] = True
    elif mutation == "state":
        payload["state_dict"].pop("pod.basis")
    elif mutation == "nonfinite":
        payload["state_dict"]["pod.basis"][0, 0] = float("nan")
    elif mutation == "best":
        payload["best_epoch"] = 0
    elif mutation == "schema":
        payload["schema"] = "in_progress_training"
    elif mutation == "scale":
        payload["state_dict"]["network.input_std"][0] = 0
    else:
        payload["basis_identity"] = "b" * 64
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_temporal_field_model(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  node_id="lstm", execution_fingerprint="a" * 64)


def test_kernel_verification_script_and_nonoverwrite(tmp_path):
    import json

    from scripts.verify_temporal_field_kernel import verify

    directory = tmp_path / "evidence"
    report = verify(directory)
    assert report["status"] == "succeeded"
    assert report["scope"] == "internal_kernel_not_jobs_api"
    assert report["production_approved"] is False
    assert set(report["metrics"]["per_variable"]) == {"synthetic_pressure", "synthetic_temperature"}
    assert report["split_windows"] == {"train": 52, "validation": 8, "test": 8}
    assert set(report["onnx_max_absolute_error"]) == {"1", "3"}
    saved = (directory / "report.json").read_bytes()
    assert json.loads(saved) == report
    with pytest.raises(FileExistsError):
        verify(directory)
    assert (directory / "report.json").read_bytes() == saved


def test_kernel_verification_retains_failure_and_does_not_fallback(tmp_path, monkeypatch):
    from scripts.verify_temporal_field_kernel import verify

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    report = verify(tmp_path / "failed-evidence", device="cuda")
    assert report["status"] == "failed"
    assert "no CPU fallback" in report["error"]["message"]
    assert (tmp_path / "failed-evidence" / "report.json").is_file()
    assert not (tmp_path / "failed-evidence" / "final-model.pt").exists()


def test_split_stages_equal_combined_without_refitting(tmp_path, monkeypatch):
    from dsnnml.models.reduction import PODReducer

    data = dataset(tmp_path)
    combined = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=2)
    projection = prepare_temporal_projection(data, n_modes=2)
    before = {name: value.clone() for name, value in projection.pod.state_dict().items()}

    def forbidden(*args, **kwargs):
        raise AssertionError("the network stage must not fit POD again")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    split = train_temporal_coefficients(data, projection, hidden_dims=[4], epochs=2)
    assert split.history == combined.history
    assert split.best_epoch == combined.best_epoch
    assert split.basis_identity == combined.basis_identity
    assert split.model.pod is not projection.pod
    for name, value in split.model.state_dict().items():
        torch.testing.assert_close(value, combined.model.state_dict()[name], rtol=0, atol=0)
    split.model.pod.field_mean.add_(1)
    for name, value in projection.pod.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["fields", "time", "axes", "split", "basis"])
def test_split_stage_rejects_incompatible_upstream(tmp_path, mutation):
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    if mutation == "fields":
        values = np.array(data.snapshots, copy=True)
        values[-1] += 1
        data = replace(data, snapshots=values)
    elif mutation == "time":
        data = replace(data, times=data.times * 2)
    elif mutation == "axes":
        data = replace(data, point_ids=("b", "a", "c"))
    elif mutation == "split":
        data = replace(data, plans={**data.plans, "test": replace(data.plans["test"], stride=2)})
    else:
        projection.pod.field_mean.add_(1)
    with pytest.raises(ValueError, match="identity mismatch"):
        train_temporal_coefficients(data, projection, hidden_dims=[4], epochs=1)


def test_projection_stage_does_not_construct_network(tmp_path, monkeypatch):
    import dsnnml.training.temporal_field_training as training

    def forbidden(*args, **kwargs):
        raise AssertionError("POD stage must not construct a neural network")

    monkeypatch.setattr(training, "TemporalFieldPredictor", forbidden)
    projection = prepare_temporal_projection(dataset(tmp_path), n_modes=2)
    assert projection.report["n_modes"] == 2


def test_projection_file_roundtrip_and_identity_rejection(tmp_path):
    data = dataset(tmp_path)
    original = prepare_temporal_projection(data, n_modes=2)
    path = tmp_path / "pod-stage.pt"
    fingerprint = "a" * 64
    digest = save_temporal_projection(original, data, path, node_id="pod", execution_fingerprint=fingerprint)
    restored = load_temporal_projection(path, data, sha256=digest, node_id="pod", execution_fingerprint=fingerprint)
    assert restored.source_identity == original.source_identity
    assert restored.basis_identity == original.basis_identity
    assert restored.report == original.report
    for key, value in original.pod.state_dict().items():
        torch.testing.assert_close(restored.pod.state_dict()[key], value, rtol=0, atol=0)
    fit = train_temporal_coefficients(data, restored, hidden_dims=[4], epochs=1)
    assert fit.basis_identity == original.basis_identity
    for overrides in ({"sha256": "b" * 64}, {"node_id": "another-pod"}, {"execution_fingerprint": "b" * 64}):
        arguments = dict(sha256=digest, node_id="pod", execution_fingerprint=fingerprint)
        arguments.update(overrides)
        with pytest.raises(ValueError, match="mismatch"):
            load_temporal_projection(path, data, **arguments)
    with pytest.raises(ValueError, match="source identity mismatch"):
        load_temporal_projection(path, replace(data, times=data.times * 2), sha256=digest,
                                  node_id="pod", execution_fingerprint=fingerprint)
    with pytest.raises(ValueError, match="schema"):
        load_temporal_field_model(path, sha256=digest, node_id="pod", execution_fingerprint=fingerprint)


@pytest.mark.parametrize("mutation", ["rank", "shape", "nan", "report", "basis", "schema"])
def test_projection_file_rejects_malformed_state(tmp_path, mutation):
    import hashlib

    data = dataset(tmp_path)
    original = prepare_temporal_projection(data, n_modes=2)
    path = tmp_path / "pod-stage.pt"
    save_temporal_projection(original, data, path, node_id="pod", execution_fingerprint="a" * 64)
    payload = torch.load(path, weights_only=True)
    if mutation == "rank":
        payload["n_modes"] = 10**9
    elif mutation == "shape":
        payload["state_dict"]["basis"] = torch.zeros(1, 1)
    elif mutation == "nan":
        payload["state_dict"]["basis"][0, 0] = float("nan")
    elif mutation == "report":
        payload["report"]["n_snapshots"] += 1
    elif mutation == "basis":
        payload["basis_identity"] = "b" * 64
    else:
        payload["schema"] = "same-grid-temporal-final-v1"
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_temporal_projection(path, data, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  node_id="pod", execution_fingerprint="a" * 64)


def test_projection_crosses_fresh_python_process(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    path = tmp_path / "pod-stage.pt"
    digest = save_temporal_projection(projection, data, path, node_id="pod", execution_fingerprint="a" * 64)
    code = """
import sys
from dsnnml.models.reduction import PODReducer
from dsnnml.training.temporal_field_data import load_temporal_field
from dsnnml.training.temporal_field_artifact import load_temporal_projection
from dsnnml.training.temporal_field_training import train_temporal_coefficients
def forbidden(*args, **kwargs):
    raise AssertionError('unexpected POD refit in child process')
PODReducer.fit = forbidden
data = load_temporal_field(sys.argv[1], field_variables=['pressure'], point_ids=['a','b','c'], sequence_length=3)
projection = load_temporal_projection(sys.argv[2], data, sha256=sys.argv[3], node_id='pod', execution_fingerprint='a'*64)
fit = train_temporal_coefficients(data, projection, hidden_dims=[4], epochs=1)
assert fit.basis_identity == sys.argv[4]
print('cross-process-training-passed')
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path / "temporal.npz"), str(path),
                             digest, projection.basis_identity], cwd=str(Path(__file__).resolve().parents[2]),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cross-process-training-passed" in result.stdout
