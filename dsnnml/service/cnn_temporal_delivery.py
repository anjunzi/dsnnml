"""Internal physical CNN/LSTM evaluation and all-or-nothing artifact commit.

The exclusive manifest is the commit point. Generation directories alone are
not deliveries. This module does not admit production graphs or register jobs.
"""
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from dsnnml.domain.cnn_geometry import layout
from dsnnml.domain.cnn_temporal_training import training_structure
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.cnn_temporal_source import _hash
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.training.streaming_regression import RegressionAccumulator
from dsnnml.training.temporal_candidate_resume import cpu_copy

CONTRACT = "cnn-temporal-delivery-v1"
MANIFEST = "cnn_temporal_delivery.json"
FILES = {"model.onnx": MAX_SNAPSHOT_BYTES, "model.pt": MAX_SNAPSHOT_BYTES,
         "report.json": 2 * 1024 * 1024, "card.json": 2 * 1024 * 1024}
_LOGGER = logging.getLogger(__name__)


def _read(path, limit):
    return _read_file(path, limit, missing_code="PARENT_ARTIFACT_MISSING")


def _json(path, value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _model_identity(model, context, best_epoch):
    digest = hashlib.sha256(_hash({"context": context, "best_epoch": best_epoch}).encode("ascii"))
    for key, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes(order="C"))
    return digest.hexdigest()


def inspect_cnn_temporal_delivery(workspace, *, expected_model_identity):
    """Read a pinned internal commit and verify every file before returning paths.

    Not a semantic model loader, signature verifier or external upload endpoint.
    Reuse in a future public runner still requires source/data eligibility checks.
    """
    workspace = Path(workspace).absolute()
    if not isinstance(expected_model_identity, str) or not re.fullmatch("[0-9a-f]{64}", expected_model_identity):
        raise ValueError("invalid CNN temporal model identity")
    manifest = json.loads(_read(workspace / MANIFEST, 64 * 1024))
    if (not isinstance(manifest, dict)
            or set(manifest) != {"contract", "run_id", "generation", "model_identity", "files"}
            or manifest["contract"] != CONTRACT or manifest["run_id"] != workspace.name
            or manifest["model_identity"] != expected_model_identity
            or not isinstance(manifest["generation"], str)
            or not re.fullmatch(r"\.cnn-temporal-delivery-[a-z0-9_]+", manifest["generation"])
            or not isinstance(manifest["files"], dict) or set(manifest["files"]) != set(FILES)):
        raise ValueError("invalid CNN temporal delivery manifest")
    root = workspace / manifest["generation"]
    for name, limit in FILES.items():
        evidence = manifest["files"][name]
        if (not isinstance(evidence, dict) or set(evidence) != {"sha256", "size_bytes"}
                or type(evidence["size_bytes"]) is not int or not 0 < evidence["size_bytes"] <= limit):
            raise ValueError("invalid CNN temporal artifact record")
        raw = _read(root / name, limit)
        if len(raw) != evidence["size_bytes"] or hashlib.sha256(raw).hexdigest() != evidence["sha256"]:
            raise ValueError("CNN temporal delivery artifact checksum mismatch")
    return {name: root / name for name in FILES}


def run_cnn_temporal_delivery(parent, workspace, artifact, parameters, training, *, expected_source_identity,
                              extraction_batch_size=16, expected_artifact_sha256=None,
                              resume_from_run=None, cancellation_token=None, evaluation_batch_size=16, event_context=None,
                              fresh_order_id=None, inference_order=None, device="cpu"):
    """Train/strictly resume, evaluate physical test histories, export and commit.

    Existing commits are rejected without updates. Failure before commit removes
    only this invocation's staging directory; completed training remains usable.
    Successful checkpoints retain the existing CNN temporal reference policy.
    """
    if type(evaluation_batch_size) is not int or not 1 <= evaluation_batch_size <= 256:
        raise ValueError("evaluation_batch_size must be an integer in [1,256]")
    workspace = Path(workspace).absolute()
    if workspace.resolve() != workspace or not workspace.is_dir():
        raise ValueError("delivery requires an existing unredirected Run workspace")
    commit = workspace / MANIFEST
    if commit.exists() or commit.is_symlink():
        raise FileExistsError("CNN temporal delivery already exists; no overwrite")

    def check(point):
        if cancellation_token is not None:
            cancellation_token.raise_if_requested(point)

    check("cnn_temporal_delivery_start")
    result = run_cnn_temporal_training(parent, workspace, artifact, parameters, training,
        expected_source_identity=expected_source_identity, extraction_batch_size=extraction_batch_size,
        expected_artifact_sha256=expected_artifact_sha256, resume_from_run=resume_from_run,
        cancellation_token=cancellation_token, event_context=event_context, fresh_order_id=fresh_order_id, device=device)
    stage, fit = result.stage, result.fit
    model, data = fit.model, stage.data
    count = len(data.target_indices["test"])
    length = data.parameters["sequence_length"]
    # Include physical histories and the largest intermediate CNN channel map.
    conv_channels = [m.out_channels for m in model.encoder.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))]
    channels = max([data.grids.shape[1], *conv_channels])
    batch = min(evaluation_batch_size, count)
    estimate = batch * length * (data.grids.shape[1] + channels) * math.prod(data.grids.shape[2:]) * 4
    estimate += batch * length * (model.encoder.feature_dim + 4 * sum(training_structure(fit.context["budget"])["hidden_dims"])) * 4
    if estimate > 32 * 1024 * 1024:
        raise ValueError("CNN temporal physical evaluation batch estimate exceeds 32 MiB")
    identity = _model_identity(model, fit.context, fit.best_epoch)
    directory = Path(tempfile.mkdtemp(prefix=".cnn-temporal-delivery-", dir=workspace))
    published = False
    try:
        with torch.random.fork_rng(devices=[]):
            evidence = _produce(directory, model, stage, fit, identity, evaluation_batch_size, check,
                                resume_source_job_id=result.resume_source_job_id, inference_order=inference_order)
        check("cnn_temporal_before_delivery_commit")
        manifest = {"contract": CONTRACT, "run_id": workspace.name, "generation": directory.name,
                    "model_identity": identity, "files": evidence}
        _json(directory / "commit.json", manifest)
        # Exclusive same-volume publication: never replace another delivery.
        os.link(directory / "commit.json", commit)
        published = True
        return manifest
    finally:
        if not published:
            # Only this newly created, validated workspace child is removed.
            if directory.parent == workspace and directory.resolve() == directory.absolute():
                try:
                    shutil.rmtree(directory)
                except OSError:
                    _LOGGER.warning("CNN temporal uncommitted staging cleanup failed", exc_info=True)


def _produce(directory, model, stage, fit, identity, batch_size, check, *, resume_source_job_id=None, inference_order=None):
    import onnxruntime as ort

    data = stage.data
    count = len(data.target_indices["test"])
    check("cnn_temporal_before_export")
    model_path = directory / "model.onnx"
    torchscript_export(model, torch.zeros(1, model.input_width), str(model_path),
        input_names=["grid_history"], output_names=["next_targets"],
        dynamic_axes={"grid_history": {0: "batch"}, "next_targets": {0: "batch"}}, opset_version=17, dynamo=False)
    if inference_order is not None:
        from dsnnml.service.cnn_temporal_inference_metadata import stamp_cnn_temporal_export

        stamp_cnn_temporal_export(model_path, order=inference_order, stage=stage, fit=fit, model_identity=identity)
    # Bound the produced model before asking ORT to parse it.
    model_bytes = _read(model_path, FILES["model.onnx"])
    check("cnn_temporal_after_export")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    accumulator = RegressionAccumulator(data.parameters["target_variables"])
    batches = set()
    try:
        for start in range(0, count, batch_size):
            check("cnn_temporal_evaluation_batch")
            windows = [data.window("test", i) for i in range(start, min(start + batch_size, count))]
            inputs = np.stack([pair[0].reshape(-1) for pair in windows])
            targets = np.stack([pair[1] for pair in windows])
            with torch.no_grad():
                expected = model(torch.from_numpy(inputs)).numpy()
            actual = session.run(None, {"grid_history": inputs})[0]
            if (actual.dtype != np.float32 or actual.shape != targets.shape or not np.isfinite(actual).all()
                    or not np.allclose(actual, expected, rtol=1e-4, atol=1e-5)):
                raise ValueError("CNN temporal ONNX physical prediction parity failed")
            accumulator.update(actual, targets)
            batches.add(len(inputs))
    finally:
        del session
    if accumulator.sample_count != count:
        raise ValueError("CNN temporal evaluation must cover every test window")
    measured, relative_l2 = accumulator.finalize()
    metrics = {key: float(getattr(measured, key)) for key in ("r2", "rmse", "mae", "mape", "max_error")}
    metrics["relative_l2"] = relative_l2
    if _model_identity(model, fit.context, fit.best_epoch) != identity:
        raise ValueError("CNN temporal selected model changed during evaluation")
    report = {"contract": CONTRACT, "model_identity": identity, "source": stage.descriptor,
        "delivery_implementation": {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "metrics_sha256": hashlib.sha256((Path(__file__).parents[1] / "training/streaming_regression.py").read_bytes()).hexdigest(),
            "onnxruntime": str(ort.__version__)},
        "training_context": fit.context,
        "training": {"history": fit.history, "best_epoch": fit.best_epoch,
                     "device": fit.context.get("training_device", "cpu"), "feature_device": "cpu",
                     "resumed_from_epoch": fit.resumed_from_epoch, "resumed_from_batch": fit.resumed_from_batch,
                     "resume_source_job_id": resume_source_job_id,
                     "checkpoint_interval_batches": fit.context["budget"]["checkpoint_interval_batches"],
                     "selection": "minimum_validation_standardized_mse", "test_used_for_selection": False},
        "evaluation": {"split": "test", "scope": "physical_grid_history_to_next_targets",
            "runtime": "onnxruntime_cpu", "sample_count": count, "batch_size": batch_size,
            "metrics_accumulation": "float64", "summary": metrics, "per_variable": measured.per_variable,
            "metric_validity": measured.metric_validity,
            "mape_unit": "ratio", "onnx_parity": {"passed": True, "rtol": 1e-4, "atol": 1e-5,
                                                    "verified_batch_sizes": sorted(batches)}},
        "encoder_data_independence_verified": False, "production_ready": False, "release_approved": False}
    from dsnnml.training.evaluation_contract import regression_evaluation

    report["evaluation"] = regression_evaluation(report["evaluation"])
    snapshot = {"contract": "cnn-temporal-inference-v1", "resume_supported": False,
                "source_required_for_native_reconstruction": True,
                "model_identity": identity, "training_context": fit.context, "source": stage.descriptor,
                "best_epoch": fit.best_epoch, "state_dict": cpu_copy(model.state_dict())}
    torch.save(snapshot, directory / "model.pt")
    loaded = decode_snapshot_bytes(_read(directory / "model.pt", FILES["model.pt"]))
    if (set(loaded) != set(snapshot) or set(loaded["state_dict"]) != set(snapshot["state_dict"])
            or any(not torch.equal(value, loaded["state_dict"][key]) for key, value in snapshot["state_dict"].items())
            or any(loaded[key] != snapshot[key] for key in snapshot if key != "state_dict")):
        raise ValueError("CNN temporal persisted inference snapshot differs from selected model")
    card = {"contract": CONTRACT, "model_identity": identity, "architecture": "frozen_CNN_then_LSTM",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "framework": "PyTorch " + str(torch.__version__),
        "num_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "normalization": {"embedded_in_onnx": True,
            "input_mean": model.encoder.input_mean.flatten().tolist(),
            "input_scale": model.encoder.input_scale.flatten().tolist(),
            "target_mean": model.network.output_mean.flatten().tolist(),
            "target_scale": model.network.output_std.flatten().tolist()},
        "source_identity": stage.descriptor["source_identity"],
        "dataset_identity": stage.descriptor["dataset_identity"], "training_parameters": fit.context["budget"],
        "input": {"name": "grid_history", "shape": [None, model.input_width], "dtype": "float32",
                  "flatten_order": "time_then_" + layout(len(data.grids.shape) - 2), "parameters": data.parameters},
        "output": {"name": "next_targets", "shape": [None, len(data.parameters["target_variables"])],
                   "variables": data.parameters["target_variables"], "value_space": "physical"},
        "prediction_horizon_steps": 1, "dynamic_axes": ["batch"], "evaluation": report["evaluation"],
        "training": report["training"], "artifacts": list(FILES),
        "limitations": ["Frozen CNN feature extraction and ONNX evaluation run on CPU",
                        "Fixed sequence length, physical axes and grid; stateless windows, not recursive rollout",
                        "Source/data independence and business accuracy thresholds are not verified",
                        "ONNX is self-contained; native weights require original CNN structure/source to reconstruct",
                        "No FMU, multi-GPU, production capacity or release approval"],
        "production_ready": False, "release_approved": False}
    _json(directory / "report.json", report)
    _json(directory / "card.json", card)
    evidence = {}
    for name, limit in FILES.items():
        raw = _read(directory / name, limit)
        evidence[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    check("cnn_temporal_delivery_files_verified")
    return evidence
