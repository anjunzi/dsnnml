"""Generate a two-state analytic example and exercise in-process HTTP + CPU workers.

Run from the repository: python -m scripts.run_pod_projection_example --output-dir NEW_DIRECTORY
No listening socket, training, GPU, deployment or existing-directory overwrite.
Requires existing service/test dependencies; installs nothing.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- native DLL import order for supported Windows runtime
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app


def run(output):
    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (root / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def ref(name, metadata):
        return ArtifactRef.from_local_file(name, root / (name + ".npz"), kind="dataset", format="npz",
                                            version="synthetic-1", metadata=metadata).to_dict()

    states = [{"name": "state_0", "unit": "1"}, {"name": "state_1", "unit": "1"}]
    controls = [{"name": "control_0", "unit": "1"}]
    outputs = [{"name": "output_0", "unit": "1"}]
    coordinates = {"coordinate_frame": "synthetic-fixed-2", "states": states}
    np.savez(root / "source.npz", A=np.diag([-1., -2.]), B=np.array([[2.], [0.]]),
             C=np.array([[2., 0.]]), D=np.array([[.4]]))
    np.savez(root / "basis.npz", basis=np.array([[1.], [0.]]), mean=np.array([3., 0.]))
    build = {"source": ref("source", {"contract_id": "pod-continuous-source-v1", **coordinates,
                                      "controls": controls, "outputs": outputs}),
             "basis": ref("basis", {"contract_id": "pod-fixed-basis-v1", **coordinates}),
             "sample_period_seconds": .25}
    save("build_request.json", build)
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        contracts = client.get("/pod-projections/contracts")
        contracts.raise_for_status()
        save("contracts.json", contracts.json())
        created = client.post("/pod-projections", json=build)
        created.raise_for_status()
        registration = created.json()
        save("registration.json", registration)
        downloaded = client.get("/pod-projections/" + registration["artifact"]["artifact_id"] + "/model")
        downloaded.raise_for_status()
        if "sha256:" + hashlib.sha256(downloaded.content).hexdigest() != registration["artifact"]["checksum"]:
            raise ValueError("download checksum mismatch")
        (root / "projection.zip").write_bytes(downloaded.content)
        times = np.arange(4) * .25
        # Analytic full-order solution with zero control; coordinate 1 is discarded.
        reference = np.column_stack((5 * np.exp(-times), 2 * np.exp(-2 * times)))
        np.savez(root / "trajectory.npz", initial_state=np.array([5., 2.]), controls=np.zeros((3, 1)),
                 times_seconds=times, reference_states=reference, reference_outputs=2 * reference[:-1, :1])
        trajectory = ref("trajectory", {"contract_id": "pod-projection-trajectory-v1", **coordinates,
                         "controls": controls, "outputs": outputs, "time_unit": "s", "control_hold": "zero_order",
                         "output_alignment": "interval_start", "projection_sha256": registration["artifact"]["checksum"][7:]})
        request = {"projection": registration["artifact"], "trajectory": trajectory}
        save("evaluation_request.json", request)
        evaluated = client.post("/pod-projections/evaluate", json=request)
        evaluated.raise_for_status()
        report = evaluated.json()
        save("evaluation_report.json", report)
        if (report["metrics"]["output_error"]["max_abs_per_coordinate"][0] >= 1e-12
                or report["metrics"]["state_error"]["rmse_per_coordinate"][1] <= 1
                or client.get("/jobs").json()["jobs"]):
            raise ValueError("analytic acceptance failed")
        recipe = json.loads((Path(__file__).resolve().parents[1] / "contracts/examples/pod-projection-recipe.json").read_text(encoding="utf-8"))
        order = {"name": "Synthetic POD projection", "recipe_snapshot": recipe, "device": "cpu",
                 "requested_delivery_format": "bundle", "idempotency_key": "pod-example",
                 "data_bindings": {"pod.source": build["source"], "pod.basis": build["basis"], "pod.trajectory": trajectory},
                 "acceptance_criteria": [{"criterion_id": "all-outputs", "metric": "max_output_relative_l2", "operator": "lte",
                                          "threshold": 1e-12, "scope": "end_to_end", "unit": "1", "required": True},
                                         {"criterion_id": "output-rmse", "metric": "rmse", "operator": "lte",
                                          "threshold": 1e-12, "scope": "output.outputs/output_0", "unit": "1", "required": True}]}
        save("production_order.json", order)
        accepted = client.post("/production-orders", json=order)
        if accepted.status_code != 202:
            raise ValueError("order rejected: " + accepted.text)
        accepted.raise_for_status()
        job_id = accepted.json()["job_id"]
        for _ in range(200):
            job = client.get("/jobs/" + job_id).json()
            if job["status"] in {"succeeded", "failed", "canceled"}:
                break
            time.sleep(.1)
        if job["status"] != "succeeded":
            raise ValueError("production order did not succeed: " + json.dumps(job))
        save("production_run.json", job)
        card = client.get("/jobs/" + job_id + "/card")
        card.raise_for_status()
        save("production_card.json", card.json())
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="必须尚不存在；保留数据、请求、登记、下载和报告")
    args = parser.parse_args()
    print(run(args.output_dir))
