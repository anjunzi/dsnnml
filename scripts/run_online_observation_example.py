"""Two-row supplied-observation HTTP example, no training or listening port.

python -m scripts.run_online_observation_example --output-dir NEW_DIRECTORY
The example (NOT the assessment API) computes CPU predictions from a toy ONNX.
Existing output directories are refused rather than overwritten.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from fastapi.testclient import TestClient
from onnx import TensorProto, helper

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app


def run(output):
    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (root / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "synthetic_identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(root / "model.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    inputs = np.array([[6.], [2.]], dtype=np.float32)
    predictions = session.run(["y"], {"x": inputs})[0]
    np.savez(root / "inputs.npz", inputs=inputs)
    np.savez(root / "observations.npz", predictions=predictions, times_seconds=np.array([0., 1.]), error_scales=np.array([100.]))
    np.savez(root / "labels.npz", targets=np.zeros((2, 1)), times_seconds=np.array([0., 1.]))
    outputs = [{"name": "y", "unit": "1"}]
    frame = "synthetic-scalar"
    model_ref = ArtifactRef.from_local_file("identity-model", root / "model.onnx", kind="model", format="onnx",
        version="synthetic-1", metadata={"contract_id": "online-model-reference-v1", "coordinate_frame": frame,
                                        "outputs": outputs}).to_dict()
    common = {"window_id": "synthetic-two-samples", "sample_ids": ["sample-1", "sample-2"],
              "outputs": outputs, "coordinate_frame": frame, "time_origin": "2026-10-01T00:00:00Z", "time_unit": "s"}
    def reference(name, metadata):
        return ArtifactRef.from_local_file(name, root / (name + ".npz"), kind="dataset", format="npz",
                                            version="synthetic-1", metadata=metadata).to_dict()
    request = {"model": model_ref, "runtime_hours": 10.,
        "observations": reference("observations", {**copy.deepcopy(common), "contract_id": "online-observation-window-v1",
            "model": {key: model_ref[key] for key in ("artifact_id", "version", "checksum")},
            "scale_reference": {"reference_id": "synthetic-fixed-scale", "version": "1"}}),
        "labels": reference("labels", {**copy.deepcopy(common), "contract_id": "online-label-window-v1",
                                      "label_source": "synthetic-zero-reference"})}
    save("request.json", request)
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        catalog = client.get("/online-observations/contracts")
        catalog.raise_for_status()
        save("contracts.json", catalog.json())
        response = client.post("/online-observations/evaluate", json=request)
        response.raise_for_status()
        report = response.json()["report"]
        save("report.json", report)
        unlabelled = {key: value for key, value in request.items() if key != "labels"}
        response = client.post("/online-observations/evaluate", json=unlabelled)
        response.raise_for_status()
        awaiting = response.json()["report"]
        save("unlabelled_report.json", awaiting)
        if client.get("/jobs").json()["jobs"]:
            raise RuntimeError("read-only example unexpectedly created a Job")
    if (report["status"] != "evaluated" or abs(report["metrics"]["mean_error"] - .04) > 1e-12
            or awaiting["status"] != "awaiting_labels" or awaiting["metrics"] is not None
            or report["execution_authorized"] or report["prediction_model_execution_verified"]):
        raise RuntimeError("observation report failed example expectations")
    save("verification.json", {"example_generated_predictions_with_cpu_onnx": True,
        "api_verified_model_execution": False, "created_jobs": 0, "training_performed": False,
        "labelled_and_unlabelled_http_checked": True})
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    print(run(parser.parse_args().output_dir))
