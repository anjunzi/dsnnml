"""One bounded synthetic CPU run through approved S3 HTTP inputs; no deployment."""

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import onnx  # Qualified Windows native import order before the app.
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from scripts.s3_inputs import environment_credentials

ROOT = Path(__file__).resolve().parents[1]
ROM_COMPONENTS = {"KrylovReducer", "BalancedTruncationReducer"}
BUNDLE_COMPONENTS = {"PODReducer", "DMDReducer", *ROM_COMPONENTS}
SAMPLES = {
    "LSTMBlackbox": ("minimal_lstm_blackbox", "lstm_training_minimal.parquet", "network.training_data"),
    "CNNFieldEncoder": ("minimal_cnn_field", "cnn_grids_minimal.npz", "cnn.training_data"),
    "FieldSurrogate": ("minimal_field_surrogate", "field_surrogate_training_minimal.npz", "surrogate.training_data"),
    "TransformerAnomalyDetector": ("minimal_transformer_anomaly", "anomaly_windows_minimal.npz", "detector.training_data"),
    "SACAgent": ("minimal_sac_simulation", "data.npz", "model.environment"),
    "ModalTruncationCompensator": ("minimal_modal_compensation", "data.npz", "modal.training_data"),
    "RBFLifter": ("minimal_rbf_reconstruction", "rbf_reconstruction_minimal.npz", "lifter.interpolation_data"),
    "PODReducer": ("minimal_reduction_rom", "snapshots_minimal.parquet", "reducer.snapshots"),
    "DMDReducer": ("minimal_reduction_rom", "snapshots_minimal.parquet", "reducer.snapshots"),
    "KrylovReducer": ("minimal_reduction_rom", "lti_system_minimal.npz", "reducer.lti_system"),
    "BalancedTruncationReducer": ("minimal_reduction_rom", "lti_system_minimal.npz", "reducer.lti_system"),
    # Acceptance label for an existing recipe, never a new component/executor.
    "FieldChain": ("minimal_field_chain", "field_training_minimal.npz", "pod.snapshots"),
    "TemporalFieldChain": ("minimal_same_grid_temporal", "snapshots_minimal.npz", "pod.snapshots"),
}


def sample_component(request):
    nodes = request.get("recipe_snapshot", {}).get("nodes", [])
    if len(nodes) == 1:
        return nodes[0].get("component")
    if {node.get("component") for node in nodes} == {"PODReducer", "GNNTopologyModel", "PINNConstraint", "PODDecoder"}:
        return "FieldChain"
    if {node.get("component") for node in nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
        return "TemporalFieldChain"
    return None


def training_parameters(request):
    nodes = request["recipe_snapshot"]["nodes"]
    return nodes[1 if sample_component(request) in {"FieldChain", "TemporalFieldChain"} else 0]["parameters"]


def bounded_sample(component, *, cnn_dimension=None):
    """Select only checked-in tiny inputs; never accept caller paths or code."""
    if component not in SAMPLES or (cnn_dimension is not None and
            (component != "CNNFieldEncoder" or type(cnn_dimension) is not int or cnn_dimension not in (1, 2, 3))):
        raise ValueError("acceptance requires a qualified synthetic component/dimension")
    sample_name, filename, binding = SAMPLES[component]
    request_file = "production_order.local.json"
    if component == "PODReducer":
        request_file = "production_order.pod.local.json"
    elif component == "DMDReducer":
        request_file = "production_order.dmd.local.json"
    elif component in ROM_COMPONENTS:
        request_file = "production_order.krylov.local.json" if component == "KrylovReducer" else "production_order.balanced_truncation.local.json"
    if cnn_dimension in (1, 3):
        sample_name, filename = f"minimal_cnn_{cnn_dimension}d", "grid_supervised.npz"
        request_file = "production_order.json"
    sample = ROOT / "sample_data" / sample_name
    request = json.loads((sample / request_file).read_text(encoding="utf-8"))
    parameters = training_parameters(request)
    if cnn_dimension == 2:
        from scripts.generate_cnn_nd_samples import parameters as designed_parameters

        parameters.pop("channels")
        parameters.pop("kernel_size")
        parameters["component_definition"] = designed_parameters(2)["component_definition"]
    if component == "SACAgent":
        parameters.update(episodes=1, horizon=4, batch_size=2)
    elif component == "RBFLifter":
        # Explicit bounded acceptance setting, not a changed product default.
        parameters["c"] = .3
        request["data_bindings"][binding]["metadata"]["contract_id"] = "rbf-interpolation-v1"
    elif component not in BUNDLE_COMPONENTS:
        parameters["epochs"] = 1
    if component in {"PODReducer", "DMDReducer"}:
        request["data_bindings"][binding]["metadata"]["contract_id"] = "field-snapshots-v1"
    elif component in ROM_COMPONENTS:
        request["data_bindings"][binding]["metadata"]["contract_id"] = "continuous-lti-v1"
    request["initialization_policy"] = "fresh"
    request.setdefault("idempotency_key", f"s3-{component}-{cnn_dimension}-acceptance")
    return request, sample / filename, binding


def verify_production_input(config, request, output, *, credentials):
    """Use only the repository's tiny synthetic data and bounded recipe."""
    nodes = request.get("recipe_snapshot", {}).get("nodes", [])
    component = sample_component(request)
    if component == "PODIdentification":
        from scripts.s3_identification_acceptance import verify_identification_input

        return verify_identification_input(config, request, Path(output), credentials=credentials)
    if component == "PODProjection":
        from scripts.s3_projection_acceptance import verify_projection_input

        return verify_projection_input(config, request, Path(output), credentials=credentials)
    if component not in SAMPLES:
        raise ValueError("acceptance requires a qualified bounded synthetic component")
    dimension = None
    if component == "CNNFieldEncoder" and "component_definition" in nodes[0].get("parameters", {}):
        from dsnnml.domain.cnn_geometry import spatial_dimension

        dimension = spatial_dimension(nodes[0]["parameters"])
    expected, data, _ = bounded_sample(component, cnn_dimension=dimension)
    parameters = training_parameters(expected)
    checksum = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    if (len(config.sources) != 1 or config.sources[0][0].checksum != checksum
            or training_parameters(request) != parameters or request.get("device") != "cpu"
            or (component in {"FieldChain", "TemporalFieldChain"} and request["recipe_snapshot"] != expected["recipe_snapshot"])
            or request.get("initialization_policy") != "fresh"
            or not isinstance(request.get("idempotency_key"), str) or not request["idempotency_key"].strip()):
        raise ValueError("acceptance requires the exact bounded synthetic dataset/recipe")
    original = json.dumps(request, sort_keys=True)
    output = Path(output)
    output.mkdir()
    report = {"status": "failed", "config_sha256": config.sha256, "component": component,
              "cnn_custom_dimension": dimension, "checks": [],
              "direct_s3_http_input": True,
              **({"execution_mode": "offline_model_reduction"} if component in ROM_COMPONENTS else
                 {"execution_mode": "offline_fit"} if component in {"PODReducer", "DMDReducer", "RBFLifter"} else
                 {"training_episodes": 1, "max_steps_per_episode": 4} if component == "SACAgent" else {"training_epochs": 1}),
              "remote_recovery_qualified": False, "production_approved": False,
              "http_transport": "in_process_TestClient", "real_storage_service_identity": "record_separately"}
    try:
        with config.open_inputs(**credentials) as inputs:
            with TestClient(create_app(jobs_dir=output / "jobs", s3_inputs=inputs)) as api:
                preflight = api.post("/production-orders/validate", json=request)
                assert preflight.status_code == 200 and preflight.json()["valid"], "preflight failed"
                if component in {"FieldSurrogate", "TransformerAnomalyDetector", "SACAgent", "ModalTruncationCompensator", "RBFLifter", *BUNDLE_COMPONENTS}:
                    assert preflight.json()["submission_ready"], "data/Shape preflight incomplete"
                if component == "FieldChain":
                    assert len(preflight.json()["dataset_validations"]) == 2, "both ports require data preflight"
                    assert len(preflight.json()["shape_validation"]["dataset_evidence"]) == 2, "both shapes require evidence"
                    report["shape_status"] = preflight.json()["shape_validation"]["status"]
                    report["submission_ready"] = preflight.json()["submission_ready"]
                elif component == "TemporalFieldChain":
                    assert preflight.json()["submission_ready"], "temporal data/Shape preflight incomplete"
                    assert len(preflight.json()["dataset_validations"]) == 1
                    assert {item["binding_name"] for item in preflight.json()["shape_validation"]["dataset_evidence"]} == {"pod.snapshots"}
                    report["shape_status"] = preflight.json()["shape_validation"]["status"]
                    report["submission_ready"] = True
                assert api.get("/production-orders").json()["orders"] == []
                report["checks"].append("original_s3_preflight_no_order_created")
                response = api.post("/production-orders", json=request)
                assert response.status_code == 202, "submission failed"
                job_id, order_id = response.json()["job_id"], response.json()["order_id"]
                report.update(job_id=job_id, order_id=order_id)
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    status = api.get(f"/jobs/{job_id}").json()
                    if status["status"] in ("succeeded", "failed", "canceled"):
                        break
                    time.sleep(.1)
                assert status["status"] == "succeeded", "bounded CPU Run did not succeed"
                order = api.get(f"/production-orders/{order_id}").json()["order"]
                evidence = order["s3_input_binding"]
                entries = evidence["bindings"] if component == "FieldChain" else [evidence]
                for entry in entries:
                    assert entry["source"] == request["data_bindings"][entry["binding_name"]]
                    assert entry["local"] == order["data_bindings"][entry["binding_name"]]
                report["checks"].append("source_mapping_and_run_committed")
                model = api.get(f"/jobs/{job_id}/" + ("bundle" if component in BUNDLE_COMPONENTS else "model"))
                assert model.status_code == 200, "model download failed"
                if component in BUNDLE_COMPONENTS:
                    with zipfile.ZipFile(io.BytesIO(model.content)) as archive:
                        expected_members = {"manifest.json", "rom.pt", "rom_matrices.npz", "report.json"} if component in ROM_COMPONENTS else {"manifest.json", "reducer.pt", "report.json"}
                        assert set(archive.namelist()) == expected_members
                        manifest = json.loads(archive.read("manifest.json"))
                        assert manifest["component"] == component
                        for name, identity in manifest["files"].items():
                            assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
                    report["bundle_sha256"] = hashlib.sha256(model.content).hexdigest()
                    report["checks"].append("offline_model_reduction_cpu_and_matrix_bundle" if component in ROM_COMPONENTS else "offline_fit_cpu_and_bundle_delivery")
                else:
                    onnx.checker.check_model(model.content)
                    report["model_sha256"] = hashlib.sha256(model.content).hexdigest()
                    report["checks"].append("offline_fit_cpu_and_onnx_delivery" if component == "RBFLifter" else
                        "one_episode_cpu_and_onnx_delivery" if component == "SACAgent" else "one_epoch_cpu_and_onnx_delivery")
                report["mapping_sha256"] = entries[0]["mapping_checksum"]
                changed = json.loads(original)
                changed["data_bindings"][entries[-1]["binding_name"]]["version"] += "-unapproved"
                assert api.post("/production-orders", json=changed).status_code == 422
                assert len(api.get("/production-orders").json()["orders"]) == 1
                report["checks"].append("unapproved_identity_rejected_without_new_order")
        with config.open_inputs(**credentials) as inputs:
            with TestClient(create_app(jobs_dir=output / "jobs", s3_inputs=inputs)) as api:
                replay = api.post("/production-orders", json=request)
                assert replay.status_code == 202, "reopened submission failed"
                assert replay.json()["job_id"] == job_id and replay.json()["idempotent_replay"]
                assert api.get(f"/production-orders/{order_id}").json()["order"] == order
                assert len(api.get("/jobs").json()["jobs"]) == 1
                report["checks"].append("recreated_app_and_client_reuse_original_run")
                report["reopen_idempotency_verified"] = True
        assert json.dumps(request, sort_keys=True) == original
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-minimal-cpu", action="store_true", required=True)
    args = parser.parse_args()
    try:
        config = load_s3_config(args.config, sha256=args.config_sha256)
        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = verify_production_input(config, request, args.output, credentials=environment_credentials())
    except Exception:
        print("S3 production acceptance failed; retained evidence, no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))


if __name__ == "__main__":
    main()
