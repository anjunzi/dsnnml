"""Owned-workspace API failure/retry smoke; never a production accuracy claim."""

import json
import os
import time


def _checkpoint_exit(context):
    from dsnnml.service.cnn_execution import execute_cnn_field
    original = context.cancellation_token
    class FaultToken:
        def raise_if_requested(self, safe_point=''):
            if original is not None:
                original.raise_if_requested(safe_point)
            if safe_point == 'cnn_batch_checkpoint_complete':
                os._exit(23)
    if not context.runtime.metadata.get('resume_source_run_id'):
        context.cancellation_token = FaultToken()
    return execute_cnn_field(context)


def _registry(component):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _checkpoint_exit))
    return registry


def verify(body, root):
    """Owned Windows CPU hard exit and supervised retry; no old-Run repair.

    Internal journal reads synchronize this smoke test, not external clients.
    Unsupported environments reject before producing any source or training.
    """
    if os.name != 'nt' or body.get('device') != 'cpu':
        raise ValueError('HPO supervised recovery smoke requires Windows CPU')
    from fastapi.testclient import TestClient
    from dsnnml.service.app import create_app
    from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
    from dsnnml.service.runner import DefaultJobRunner
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    root.mkdir(parents=True, exist_ok=True)
    with TestClient(create_app(jobs_dir=root / "jobs", runner=DefaultJobRunner(execution_backends=backends))) as client:
        return _verify(client, body, root)


def _verify(client, body, root):
    import numpy as np

    from dsnnml.domain.artifacts import ArtifactRef

    request = json.loads(json.dumps(body))
    request["requested_delivery_format"] = "onnx"
    request['delivery_options'] = {'onnx_simplify': False, 'fmu_readiness_check': False}
    request.pop("idempotency_key", None)
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(epochs=2, batch_size=4, checkpoint_interval_batches=1,
                      hpo={"search_space": {"lr": [.001]}, "max_trials": 1,
                           "timeout_seconds": 120, "seed": 9})
    binding_name = next(iter(request["data_bindings"]))
    original = ArtifactRef.from_value(request["data_bindings"][binding_name])
    with np.load(original.local_path(), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    path = root / "hpo-partial.npz"
    np.savez(path, **arrays)
    request["data_bindings"][binding_name] = ArtifactRef.from_local_file(
        "hpo-partial-synthetic", path, kind="dataset", format="npz",
        metadata={**original.metadata, "dataset_version": "hpo-partial-synthetic-v1"}).to_dict()
    response = client.post("/production-orders", json=request)
    response.raise_for_status()
    first = response.json()["job_id"]

    def wait(job, expected):
        end = time.monotonic() + 180
        while time.monotonic() < end:
            status = client.get("/jobs/" + job).json()
            if status["status"] in {"failed", "canceled", "succeeded"}:
                if status["status"] != expected:
                    raise ValueError(str(status))
                return status
            time.sleep(.05)
        raise TimeoutError("HPO retry timed out")

    failed = wait(first, "failed")
    if "exitcode=23" not in str(failed):
        raise ValueError("source did not fail at the controlled checkpoint: " + str(failed))
    pointer, = (root / "jobs" / first / "hpo").glob("*/search-state.json")
    before = pointer.read_bytes()
    source = json.loads(before)
    manifest = source["active_checkpoint"]["checkpoint_pointer"]["manifest"]
    if manifest["completed_epoch"] >= parameters["epochs"]:
        raise ValueError("fault arrived after candidate completion")
    if client.get("/jobs/" + first + "/model").status_code != 409:
        raise ValueError("failed HPO source was downloadable")
    response = client.post("/jobs/" + first + "/retry", json={"reason": "resume synthetic candidate"})
    response.raise_for_status()
    second = response.json()["job_id"]
    status = wait(second, "succeeded")
    summary = status["summary"]
    recovered = summary["resumed_candidate"]
    if (recovered is None or recovered["trial"] != 1
            or recovered["resumed_from_epoch"] != manifest["completed_epoch"]
            or recovered["resumed_from_batch"] != manifest.get("completed_batches", 0)
            or recovered["replay_reserved_epochs"] != 1
            or summary["search_budget"]["reserved_epochs"] != 3
            or pointer.read_bytes() != before):
        raise ValueError("HPO partial recovery identity/progress/budget mismatch")
    card = client.get("/jobs/" + second + "/card").json()
    if card["job_id"] != second or card["training"]["resumed_candidate"] != recovered:
        raise ValueError("HPO partial recovery model card mismatch")
    stages = client.get("/jobs/" + second + "/stages").json()
    if stages[0]["execution_runtime"]["executor"] != "node_process":
        raise ValueError("HPO recovery did not use an isolated worker")
    client.get("/jobs/" + second + "/model").raise_for_status()
    return {"component": "cnn_hpo_partial_retry", "source_job_id": first, "job_id": second,
            "source_fault_mode": "supervised_node_checkpoint_exit", "retry_executor": "node_process",
            "resumed_candidate": recovered, "search_budget": summary["search_budget"]}
