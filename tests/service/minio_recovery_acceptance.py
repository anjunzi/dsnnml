"""Explicit owned-MinIO acceptance; not collected or started by ordinary pytest.

Uses only the existing synthetic bootstrap and public HTTP routes. No root
credentials enter algorithm clients; source checkpoints stay on local storage.
"""

import argparse
import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs
from scripts.s3_production_acceptance import SAMPLES, sample_component, training_parameters
from scripts.verify_minio_production_inputs import verify
from tests.service.s3_recovery_support import epoch_exit_registry as _registry
from tests.service.s3_recovery_support import terminal
from tests.service.s3_socket_acceptance import socket_api


def files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def validate_recovery_selection(component, *, network=False, owner_exit=False, extra_generation=False):
    """Reject incompatible modes before the bootstrap uploads or trains."""
    if component == "TemporalFieldChain":
        if not network or owner_exit or extra_generation:
            raise ValueError("temporal MinIO acceptance requires network HTTP and the bounded two-epoch recorded node exit")
    if component == "ModalTruncationCompensator" and owner_exit:
        raise ValueError("modal MinIO acceptance qualifies recorded node exits, not service owner exit")
    if component in {"KrylovReducer", "BalancedTruncationReducer"}:
        if not network or owner_exit or extra_generation:
            raise ValueError("ROM acceptance requires network HTTP with its fixed three-generation stage scenario; owner-exit is not qualified")
    if component in {"PODReducer", "DMDReducer"}:
        if not network or owner_exit or extra_generation:
            raise ValueError("reducer acceptance uses its fixed three-Run network HTTP case; epoch/owner/extra-generation options are not qualified")
    if component == "SACAgent" and (owner_exit or extra_generation):
        raise ValueError("SAC owner-exit/multigeneration MinIO acceptance is not qualified here")


def verify_recovery(config, request, output, *, credentials, denied_credentials, network=False,
                    owner_exit=False, extra_generation=False):
    component = sample_component(request)
    validate_recovery_selection(component, network=network, owner_exit=owner_exit, extra_generation=extra_generation)
    if component == "TemporalFieldChain":
        from tests.service.minio_temporal_acceptance import verify_temporal

        return verify_temporal(config, request, output, credentials=credentials, denied_credentials=denied_credentials)
    if component in {"KrylovReducer", "BalancedTruncationReducer"}:
        from tests.service.minio_rom_acceptance import verify_rom

        return verify_rom(config, request, output, credentials=credentials, denied_credentials=denied_credentials)
    if component in {"PODReducer", "DMDReducer"}:
        from tests.service.minio_reduction_acceptance import verify_reducer

        return verify_reducer(config, request, output, credentials=credentials, denied_credentials=denied_credentials)
    output.mkdir()
    report = {"status": "failed", "checks": [], "http_transport": "in_process_TestClient",
              "checkpoint_storage": "local_persistent_jobs", "production_approved": False,
              "max_epochs_per_run": 2, "remote_checkpoint_recovery": False}
    if network:
        report["http_transport"] = "root_and_denials_TestClient_retry_and_retrain_real_loopback_serve"
    report["failure_window"] = "service_owner_exit" if owner_exit else "training_node_exit"
    completed_epoch = 2 if extra_generation else 1
    report["max_epochs_per_run"] = completed_epoch + 1
    try:
        request = deepcopy(request)
        progress = "modal/in_progress" if component == "ModalTruncationCompensator" else "checkpoints/in_progress"
        unit = "episode" if component == "SACAgent" else "epoch"
        if component == "SACAgent":
            report.pop("max_epochs_per_run")
            report.update(max_episodes_per_run=2, max_steps_per_episode=4)
        request["idempotency_key"] = "real-minio-recovery-root"
        training_parameters(request)["episodes" if component == "SACAgent" else "epochs"] = completed_epoch + 1
        jobs = output / "jobs"
        backend = NodeExecutionBackendRegistry()
        backend.register(NodeProcessExecutionBackend(_registry))
        if owner_exit:
            from tests.service.minio_owner_exit import failed_source
            from tests.service.owned_process_support import _preserved_files

            source = failed_source(output, output.parent / "service.json", config.sha256,
                                   request, credentials=credentials)
            report["checks"].append("real_owner_exit_74_recorded_node_observed_stopped")
        else:
            with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=backend)
            )) as api:
                accepted = api.post("/production-orders", json=request)
                assert accepted.status_code == 202, "synthetic root refused"
                source = accepted.json()["job_id"]
                assert terminal(api, source)["status"] == "failed", "expected supervised node exit"
                # CNN/Transformer/SAC commit before their progress event; this fault
                # exits at that commit. LSTM/Field emit before committing.
                assert [e["epoch"] for e in api.get(f"/jobs/{source}/events").json()
                        if e["event"] == "epoch"] == ([] if component in {"CNNFieldEncoder", "TransformerAnomalyDetector", "SACAgent"} else [1])
                pointer = next((jobs / source / progress).glob("*-resume.json"))
                assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == 1
        root_id = source
        ancestors = [source]
        if extra_generation:
            second_backend = NodeExecutionBackendRegistry()
            second_backend.register(NodeProcessExecutionBackend(partial(_registry, epoch=2)))
            with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=second_backend)
            )) as api:
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "real-minio-generation2"})
                assert response.status_code == 202, "second generation refused"
                source = response.json()["job_id"]
                failed = terminal(api, source)
                assert failed["status"] == "failed" and failed["root_job_id"] == root_id
                assert failed["attempt"] == 2
                assert [e["epoch"] for e in api.get(f"/jobs/{source}/events").json()
                        if e["event"] == "epoch"] == ([] if component in {"CNNFieldEncoder", "TransformerAnomalyDetector"} else [2])
                pointer = next((jobs / source / progress).glob("*-resume.json"))
                assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == 2
                ancestors.append(source)
            report["checks"].append("second_recorded_failure_only_epoch2_same_root_and_order")
        source_files = _preserved_files if owner_exit else files

        def ancestor_files():
            return {ancestor: source_files(jobs / ancestor) for ancestor in ancestors}

        preserved = ancestor_files()
        cached = files(config.cache_root)
        # Construct the public adapter with a real server-side wrong-scope STS
        # session. It can see the local cache, but cannot read the pinned object.
        with S3RemoteArtifactStore.connect(config.profile, **denied_credentials) as store:
            denied = S3ProductionInputs(S3DatasetMaterializer(config.cache_root, store=store),
                                        approved_sources=config.sources)
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=denied)) as api:
                retry = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "denied-retry"})
                assert retry.status_code in (409, 422), "wrong-scope retry accepted"
                retrain = api.post(f"/jobs/{source}/retrain", json={
                    "idempotency_key": "denied-retrain", "initialization_policy": "fresh"})
                assert retrain.status_code == 422, "wrong-scope retrain accepted"
                assert len(api.get("/jobs").json()["jobs"]) == len(ancestors)
                assert len(api.get("/production-orders").json()["orders"]) == 1
        assert files(config.cache_root) == cached and ancestor_files() == preserved
        report["checks"].append("real_wrong_scope_session_refuses_retry_and_retrain_without_mutation")
        @contextmanager
        def success_api():
            if network:
                with socket_api(output.parent / "service.json", config.sha256, jobs,
                                output / "serve.log", credentials=credentials, source_job_id=source) as api:
                    yield api
            else:
                with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                    jobs_dir=jobs, s3_inputs=inputs
                )) as api:
                    yield api

        with success_api() as api:
            body = {"idempotency_key": "real-minio-strict-retry"}
            response = api.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, "valid strict retry refused"
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", "strict recovery failed"
            assert result["summary"]["resumed_from_" + unit] == completed_epoch
            assert result["summary"]["resume_source_job_id"] == source
            assert result["root_job_id"] == root_id and result["attempt"] == len(ancestors) + 1
            assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json()
                    if e["event"] == "epoch"] == [completed_epoch + 1]
            assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            assert api.get(f"/jobs/{target}/model").status_code == 200
            original = api.get(f"/production-orders/{result['order_id']}").json()["order"]
            report["checks"].append("recorded_stop_strict_retry_only_remaining_" + unit + "_and_idempotent_model_delivery")
            body = {"idempotency_key": "real-minio-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{target}/retrain", json=body)
            assert response.status_code == 202, "explicit fresh retrain refused"
            fresh = response.json()
            fresh_result = terminal(api, fresh["job_id"])
            assert fresh_result["status"] == "succeeded", "explicit fresh retrain failed"
            assert fresh["order_id"] != result["order_id"] and not fresh_result.get("source_job_id")
            assert [e["epoch"] for e in api.get(f"/jobs/{fresh['job_id']}/events").json()
                    if e["event"] == "epoch"] == list(range(1, completed_epoch + 2))
            fresh_order = api.get(f"/production-orders/{fresh['order_id']}").json()["order"]
            assert fresh_order["s3_input_binding"] == original["s3_input_binding"]
            assert fresh_order["configuration_source"]["job_id"] == target
            assert api.post(f"/jobs/{target}/retrain", json=body).json()["job_id"] == fresh["job_id"]
            report["checks"].append("explicit_fresh_independent_order_all_" + unit + "s_original_s3_identity")
        assert ancestor_files() == preserved and files(config.cache_root) == cached
        report.update(status="passed", source_job_id=source, retry_job_id=target,
                      retrain_job_id=fresh["job_id"], source_files_sha256=preserved,
                      root_job_id=root_id, **{"completed_" + unit: completed_epoch}, ancestors=ancestors)
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--component", choices=tuple(SAMPLES), default="LSTMBlackbox")
    parser.add_argument("--cnn-dimension", choices=(1, 2, 3), type=int)
    parser.add_argument("--run-minimal-cpu", required=True, action="store_true")
    parser.add_argument("--network-http", action="store_true",
                        help="Run successful retry/retrain through the existing loopback serve CLI")
    parser.add_argument("--owner-exit", action="store_true",
                        help="Exit only the owned synthetic service after its first committed epoch")
    parser.add_argument("--extra-failed-generation", action="store_true",
                        help="Add one real supervised failed retry at epoch2; final target runs only epoch3")
    args = parser.parse_args()
    try:
        validate_recovery_selection(args.component, network=args.network_http, owner_exit=args.owner_exit,
                                    extra_generation=args.extra_failed_generation)
        result = verify(config_root=args.config_root.resolve(), output=args.output.resolve(),
                        prefix=args.prefix, expected_image=args.expected_image, component=args.component,
                        cnn_dimension=args.cnn_dimension,
                        recovery_verifier=partial(verify_recovery, network=args.network_http,
                                                  owner_exit=args.owner_exit,
                                                  extra_generation=args.extra_failed_generation))
    except Exception:
        print("Owned MinIO recovery acceptance failed; preserve evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "recovery": result["recovery"]["checks"]}))


if __name__ == "__main__":
    main()
