"""Minimal synthetic image delivery through the existing production API."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from dsnnml.service.app import create_app
from scripts.prepare_sample_data import prepare


@pytest.mark.skipif(sys.platform != "linux", reason="classification HTTP only qualified on Linux")
def test_synthetic_image_cpu_delivery_matches_downloaded_model(tmp_path, record_property):
    root = tmp_path / "samples"
    prepare(root)
    data = root / "minimal_image_classifier/images.npz"
    original = data.read_bytes()
    order = json.loads((data.parent / "production_order.json").read_bytes())
    assert order["device"] == "cpu" and order["initialization_policy"] == "fresh"
    if "DSNNML_TEST_CUDA" in os.environ:
        order["device"] = os.environ["DSNNML_TEST_CUDA"]
        assert re.fullmatch(r"cuda:[0-9]+", order["device"])
    assert order["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] == 1
    assert order["data_bindings"]["image.training_data"]["metadata"]["synthetic"] is True
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        preview = api.post("/production-orders/validate", json=order)
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        assert preview.json()["resolved_device"] == order["device"]
        assert api.get("/jobs").json()["jobs"] == []
        submitted = api.post("/production-orders", json=order)
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]
        endpoint = "/jobs/" + job_id
        repeated = api.post("/production-orders", json=order)
        assert repeated.status_code == 202 and repeated.json()["job_id"] == job_id, repeated.text
        run = _wait_for_image(api, endpoint)
        response = api.get(endpoint + "/card")
        assert response.status_code == 200, response.text
        card = response.json()
        schema = Path(__file__).resolve().parents[2] / "contracts/image-classifier-model-card-v1.schema.json"
        Draft202012Validator(json.loads(schema.read_bytes())).validate(card)
        assert card["job_id"] == job_id
        assert card["training"]["device"] == run["device"] == order["device"]
        assert card["dataset"]["checksum"] == "sha256:" + hashlib.sha256(original).hexdigest()
        assert card["training"]["epochs"] == card["training"]["best_epoch"] == 1
        assert card["training"]["batch_size"] == 32
        assert card["training_resume_supported"] is card["production_approved"] is False
        response = api.get(endpoint + "/model")
        assert response.status_code == 200, response.text
        model = response.content
        assert card["model"] == run["summary"]["image_model"]
        assert len(model) == card["model"]["size_bytes"]
        assert "sha256:" + hashlib.sha256(model).hexdigest() == card["model"]["checksum"]
        onnx.checker.check_model(onnx.load_from_string(model))
        fresh = {"idempotency_key": "image-fresh-copy"}
        copied = api.post(endpoint + "/retrain", json=fresh)
        assert copied.status_code == 202, copied.text
        child = copied.json()
        assert child["job_id"] != job_id and child["order_id"] != submitted.json()["order_id"]
        replay = api.post(endpoint + "/retrain", json=fresh).json()
        assert replay["idempotent_replay"] and replay["job_id"] == child["job_id"]
        child_url = "/jobs/" + child["job_id"]
        second = _wait_for_image(api, child_url)
        second_card = api.get(child_url + "/card").json()
        Draft202012Validator(json.loads(schema.read_bytes())).validate(second_card)
        assert second_card["job_id"] == child["job_id"]
        assert second_card["training"]["device"] == second["device"] == order["device"]
        assert second_card["training_resume_supported"] is False
        assert second_card["dataset"]["checksum"] == card["dataset"]["checksum"]
        assert api.get(endpoint + "/model").content == model
        assert api.post(endpoint + "/retry", json={}).status_code == 409
        assert api.post(endpoint + "/retrain", json={"device": "cuda:9999"}).status_code == 422
        assert len(api.get("/jobs").json()["jobs"]) == 2
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    input_, = session.get_inputs()
    output_, = session.get_outputs()
    assert (input_.name, input_.type, input_.shape) == ("images", "tensor(uint8)", ["batch", 3, 32, 32])
    assert (output_.name, output_.type, output_.shape) == ("logits", "tensor(float)", ["batch", 100])
    with np.load(data, allow_pickle=False) as arrays:
        held = arrays["split"] == 2
        pixels, labels = arrays["images"][held], arrays["labels"][held]
    singles = np.concatenate([session.run(["logits"], {"images": x[None]})[0] for x in pixels])
    assert singles.shape == (100, 100) and np.isfinite(singles).all()
    if "DSNNML_TEST_ORT_CUDA" in os.environ:
        from dsnnml.inference import CudaOnnxSession

        cuda_session = CudaOnnxSession(model, device=os.environ["DSNNML_TEST_ORT_CUDA"])
        for batch in (1, 2, 4):
            actual = cuda_session.run(["logits"], {"images": pixels[:batch]})[0]
            np.testing.assert_allclose(actual, singles[:batch], rtol=2e-4, atol=1e-5)
        proof = cuda_session.execution_info()
        print("ResNet-18", proof)
        assert {"Conv", "FusedConv"}.intersection(proof["cuda_ops"])
    for batch in (1, 2, 4):
        actual = session.run(["logits"], {"images": pixels[:batch]})[0]
        np.testing.assert_allclose(actual, singles[:batch], rtol=2e-4, atol=1e-5)
    # Independent scalar ranking, including the contract's lower-class-ID tie break.
    hits = []
    for logits, label in zip(singles, labels):
        ranking = sorted(range(100), key=lambda index: (-float(logits[index]), index))
        hits.append((int(label), int(ranking[0] == label), int(label in ranking[:5])))
    expected = [{"class_id": label, "support": 1, "top1_correct": one, "top5_correct": five}
                for label, one, five in sorted(hits)]
    assert card["evaluation"]["by_class"] == expected
    assert card["evaluation"]["metrics"] == {
        "rows": 100, "top1": sum(row[1] for row in hits) / 100,
        "top5": sum(row[2] for row in hits) / 100,
    }
    assert data.read_bytes() == original
    receipt = dict(job_id=job_id, workspace=str(tmp_path), model=card["model"], device=order["device"],
                   dataset=card["dataset"], metrics=card["evaluation"]["metrics"],
                   independent_onnx_batches=[1, 2, 4], holdout_recomputed_rows=100,
                   pytorch_parity="existing executor before delivery; not independently rerun",
                   synthetic=True, accuracy_gate=False, idempotent=True)
    (tmp_path / "acceptance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    record_property("acceptance", json.dumps(receipt, sort_keys=True))


def _wait_for_image(api, endpoint):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = api.get(endpoint)
        assert response.status_code == 200, response.text
        run = response.json()
        if run["status"] in {"succeeded", "failed", "canceled"}:
            assert run["status"] == "succeeded", run
            return run
        time.sleep(.1)
    api.post(endpoint + "/cancel", json={"reason": "sample acceptance timeout"})
    pytest.fail("synthetic image acceptance timeout")
