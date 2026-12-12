"""Synthetic same-grid POD/LSTM/decoder kernel evidence, NOT a jobs API test."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from dsnnml.export.torchscript import torchscript_export

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsnnml.training.temporal_field_artifact import (  # noqa: E402
    load_temporal_field_model,
    load_temporal_projection,
    save_temporal_field,
    save_temporal_projection,
)
from dsnnml.training.temporal_field_data import load_temporal_field  # noqa: E402
from dsnnml.training.temporal_field_training import (  # noqa: E402
    evaluate_temporal_field,
    prepare_temporal_projection,
    train_temporal_coefficients,
)


def verify(directory, *, device="cpu"):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "scope": "internal_kernel_not_jobs_api",
              "production_approved": False, "python": platform.python_version(),
              "torch": str(torch.__version__), "device_requested": device,
              "data_kind": "synthetic_single_trajectory", "output_directory": str(directory)}
    try:
        times = np.arange(80, dtype=np.float64) * 0.1
        position = np.linspace(0, 1, 4, dtype=np.float64)
        pressure = np.sin(times[:, None] + position[None, :])
        temperature = 10 + np.cos(times[:, None] - position[None, :])
        snapshots = np.stack([pressure, temperature], axis=-1).astype(np.float32)
        source = directory / "snapshots.npz"
        np.savez(source, times=times, snapshots=snapshots)
        parameters = {"field_variables": ["synthetic_pressure", "synthetic_temperature"],
                      "point_ids": ["point-0", "point-1", "point-2", "point-3"],
                      "sequence_length": 4, "stride": 1,
                      "train_fraction": 0.70, "validation_fraction": 0.15}
        training = {"hidden_dims": [8], "n_modes": 2, "epochs": 4, "batch_size": 8, "seed": 42}
        (directory / "parameters.json").write_text(json.dumps({"data": parameters, "training": training},
                                                               indent=2), encoding="utf-8")
        data = load_temporal_field(source, **parameters)
        fingerprint = hashlib.sha256(json.dumps({"source": hashlib.sha256(source.read_bytes()).hexdigest(),
                                                "data": parameters, "training": training, "device": device},
                                               sort_keys=True).encode()).hexdigest()
        projection = prepare_temporal_projection(data, n_modes=training["n_modes"])
        projection_path = directory / "pod-stage.pt"
        projection_digest = save_temporal_projection(projection, data, projection_path,
                                                     node_id="temporal-pod", execution_fingerprint=fingerprint)
        restored_projection = load_temporal_projection(projection_path, data, sha256=projection_digest,
                                                       node_id="temporal-pod", execution_fingerprint=fingerprint)
        network_training = {key: value for key, value in training.items() if key != "n_modes"}
        fit = train_temporal_coefficients(data, restored_projection, device=device, **network_training)
        report["projection_sha256"] = projection_digest
        model_path = directory / "final-model.pt"
        digest = save_temporal_field(fit, model_path, node_id="temporal-network", execution_fingerprint=fingerprint,
                                    data=data)
        restored = load_temporal_field_model(model_path, sha256=digest, node_id="temporal-network",
                                             execution_fingerprint=fingerprint)
        report["metrics"] = evaluate_temporal_field(restored, data, batch_size=3)
        report["split_windows"] = {name: len(plan) for name, plan in data.plans.items()}
        report["best_epoch"] = restored.best_epoch
        width = restored.model.sequence_length * restored.model.field_dim
        exported = directory / "next-field.onnx"
        torchscript_export(restored.model, torch.zeros(1, width), str(exported), opset_version=17,
                          input_names=["history"], output_names=["next_field"],
                          dynamic_axes={"history": {0: "batch"}, "next_field": {0: "batch"}})
        onnx.checker.check_model(onnx.load(str(exported)))
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        errors = {}
        for count in (1, 3):
            histories = np.stack([data.flat_fields[window].reshape(-1)
                                  for window, _ in data.plans["test"]][:count])
            with torch.no_grad():
                expected = restored.model(torch.tensor(histories)).numpy()
            actual = session.run(None, {"history": histories})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            if actual.shape != (count, data.flat_fields.shape[1]):
                raise ValueError("ONNX physical output shape mismatch")
            errors[str(count)] = float(np.max(np.abs(actual - expected)))
        report.update(status="succeeded", artifact_sha256=digest, onnx_max_absolute_error=errors,
                      onnx_input_shape=["batch", width], onnx_output_shape=["batch", restored.model.field_dim],
                      flatten_order="history:time,point,variable; output:point,variable; C order")
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="A new directory; existing content is never overwritten")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:ordinal]; unavailable CUDA is an error")
    args = parser.parse_args(argv)
    try:
        report = verify(args.output_dir, device=args.device)
    except Exception as exc:
        report = {"status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)}}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
