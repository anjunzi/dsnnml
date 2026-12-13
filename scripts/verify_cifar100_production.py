"""Exercise the existing production HTTP endpoints with the bounded official subset."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def order_for(data, digest):
    return {
        "name": "CIFAR-100 subset qualification", "device": "cpu", "initialization_policy": "fresh",
        "requested_delivery_format": "onnx", "idempotency_key": "cifar100-http-qualification-v1",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "recipe_snapshot": {"graph_id": "cifar100-classifier-v1", "name": "CIFAR-100 ResNet-18",
            "training_mode": "staged", "nodes": [{"node_id": "image", "component": "ResNet18ImageClassifier",
                "kind": "neural_network", "trainable": True, "input_ports": ["training_data"],
                "output_ports": ["predictions"], "parameters": {"epochs": 1}}],
            "edges": [], "output_node": "image"},
        "data_bindings": {"image.training_data": {"artifact_id": "cifar100-official-train-1000-v1",
            "uri": data.resolve(strict=True).as_uri(), "kind": "dataset", "format": "npz", "checksum": digest,
            "version": "v1-" + digest[7:23], "metadata": {"contract_id": "cifar100-train-subset-v1"}}},
    }


def verify(data, workspace, *, device="cpu"):
    from fastapi.testclient import TestClient
    from jsonschema import Draft202012Validator

    from dsnnml.service.app import create_app

    manifest = json.loads((data.parent / "benchmark_manifest.json").read_bytes())
    assert manifest["source_split"] == "official_train" and manifest["official_test_used"] is False
    digest = "sha256:" + manifest["sha256"]
    order = order_for(data, digest)
    order["device"] = device
    workspace.mkdir(parents=True, exist_ok=False)
    with TestClient(create_app(jobs_dir=workspace / "jobs")) as api:
        preflight = api.post("/production-orders/validate", json=order)
        assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
        assert preflight.json()["shape_validation"]["status"] == "passed", preflight.text
        submitted = api.post("/production-orders", json=order)
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]
        endpoint = "/jobs/" + job_id
        repeated = api.post("/production-orders", json=order)
        assert repeated.status_code == 202 and repeated.json()["job_id"] == job_id, repeated.text
        deadline = time.monotonic() + 135
        while True:
            response = api.get(endpoint)
            assert response.status_code == 200, response.text
            run = response.json()
            if run["status"] in {"succeeded", "failed", "canceled"}:
                break
            assert time.monotonic() < deadline, run
            time.sleep(.5)
        assert run["status"] == "succeeded", run
        card_response = api.get(endpoint + "/card")
        assert card_response.status_code == 200, card_response.text
        card = card_response.json()
        assert card["training"]["device"] == run["device"] == preflight.json()["resolved_device"]
        schema = Path(__file__).resolve().parents[1] / "contracts/image-classifier-model-card-v1.schema.json"
        Draft202012Validator(json.loads(schema.read_bytes())).validate(card)
        model = api.get(endpoint + "/model")
        assert model.status_code == 200 and model.headers["content-type"] == "application/octet-stream"
        assert card["dataset"]["checksum"] == digest
        assert card["model"] == run["summary"]["image_model"]
        assert len(model.content) == card["model"]["size_bytes"]
        assert "sha256:" + hashlib.sha256(model.content).hexdigest() == card["model"]["checksum"]
        assert card["inference"]["verified_batches"] == [1, 2, 4]
        assert not list(workspace.rglob("*.pt"))
    report = {"status": "passed", "job_id": job_id, "dataset_sha256": digest, "model": card["model"],
              "training_device": run["device"], "inference_device": "cpu",
              "metrics": card["evaluation"]["metrics"], "verified_batches": card["inference"]["verified_batches"],
              "idempotent": True, "official_test_used": False, "accuracy_gate": False}
    with (workspace / "http_acceptance.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="training only: cpu or cuda:N")
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.workspace, device=args.device), indent=2))
