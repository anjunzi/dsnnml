"""Minimal one-epoch CPU parent, read-only review; no candidate training."""

import copy
import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.online_candidate_review import declared_update_evidence
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_sample_provenance import manifest


def evidence_inputs():
    def ref(prefix):
        return {"metadata": {"sample_provenance": manifest(prefix)}}
    parent = ref("parent")
    candidate = {"artifact": ref("candidate"), "assessment": {
        "retention_data": ref("retention"), "adaptation_data": ref("adaptation")}}
    window = {"window_id": "w", "sample_ids": ["candidatetrain0", "adaptationtest1"]}
    return parent, {}, candidate, window, "synthetic-fixture"


def test_direct_parent_declarations_and_explicit_incomplete_history():
    args = evidence_inputs()
    report = declared_update_evidence(*args)
    assert report["parent_history"] == "fresh_parent_declarations_checked"
    assert [v["role"] for v in report["mapping"]] == ["candidate_data", "adaptation_data"]
    assert not report["numeric_input_label_equivalence_verified"] and not report["sample_novelty_verified"]
    args[1]["incremental"] = {"parent_job_id": "ancestor"}
    assert declared_update_evidence(*args)["parent_history"] == "direct_parent_only"
    args[0]["metadata"].clear()
    assert declared_update_evidence(*args)["parent_history"] == "missing_manifest"


@pytest.mark.parametrize("fault", ["parent_id", "parent_group", "retention_train", "namespace", "unmapped", "no_assessment", "missing_manifest"])
def test_contradictory_update_declarations_fail(fault):
    args = evidence_inputs()
    parent, _, candidate, window, _ = args
    rows = candidate["artifact"]["metadata"]["sample_provenance"]["splits"]["train"]
    if fault == "parent_id":
        rows["sample_ids"][0] = "parenttest0"
        window["sample_ids"][0] = "parenttest0"
    elif fault == "parent_group":
        rows["group_ids"][0] = "parenttrain"
    elif fault == "retention_train":
        candidate["assessment"]["retention_data"]["metadata"]["sample_provenance"]["splits"]["test"]["group_ids"][0] = "parentvalidation"
    elif fault == "namespace":
        parent["metadata"]["sample_provenance"]["namespace"] = "other"
    elif fault == "unmapped":
        window["sample_ids"][0] = "candidatevalidation0"
    elif fault == "no_assessment":
        candidate.pop("assessment")
    else:
        candidate["artifact"]["metadata"].clear()
    with pytest.raises(ValueError):
        declared_update_evidence(*args)


def test_retention_can_reuse_parent_test_not_parent_training():
    args = evidence_inputs()
    args[2]["assessment"]["retention_data"]["metadata"]["sample_provenance"]["splits"]["test"] = copy.deepcopy(
        args[0]["metadata"]["sample_provenance"]["splits"]["test"])
    assert declared_update_evidence(*args)["parent_history"] == "fresh_parent_declarations_checked"


@pytest.mark.parametrize("admission", [False, True, "race", "retry", "cancel", "drift", "drift_retry", "drift_cancel"])
def test_real_cpu_parent_review_reuses_preflight_and_creates_no_candidate(tmp_path, monkeypatch, admission):
    import onnxruntime as ort

    with_drift = isinstance(admission, str) and admission.startswith("drift")
    path = tmp_path / "parent.npz"
    arrays = _dataset(path)
    order = _request(path)
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["epochs"] = 1
    sizes = tuple(len(arrays[s + "_grids"]) for s in ("train", "validation", "test"))
    parent_ref = order["data_bindings"]["cnn.training_data"]
    parent_ref["metadata"]["sample_provenance"] = manifest("parent", sizes)
    parent_ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    if with_drift:
        parent_ref["metadata"].update(input_variables=parameters["input_variables"], output_variables=parameters["output_variables"])
    candidate_arrays = {k: value + .1 if k.endswith("targets") else value for k, value in arrays.items()}
    if admission in ("drift_retry", "drift_cancel"):
        candidate_arrays = {k: value + 1000 if k.endswith("grids") else value for k, value in candidate_arrays.items()}
    def ref(name, contents):
        file = tmp_path / (name + ".npz")
        np.savez(file, **contents)
        return ArtifactRef.from_local_file(name, file, kind="dataset", format="npz", version="v1", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": "v1",
            "input_variables": parameters["input_variables"], "output_variables": parameters["output_variables"],
            "sample_provenance": manifest(name, sizes)}).to_dict()
    candidate = {"artifact": ref("candidate", candidate_arrays), "epochs": 1, "reason": "synthetic review",
        "device": "cpu", "idempotency_key": "online-fixture", "assessment": {"retention_data": ref("retention", arrays),
                                           "adaptation_data": ref("adaptation", candidate_arrays)}}
    runner = None
    if admission in ("cancel", "drift_cancel"):
        from tests.service.test_cnn_resume_api import _inline_runner

        runner = _inline_runner()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        assert _wait(client, job_id)["status"] == "succeeded"
        model_path = tmp_path / "model.onnx"
        model_path.write_bytes(client.get(f"/jobs/{job_id}/model").content)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        predictions = session.run(None, {session.get_inputs()[0].name: candidate_arrays["train_grids"][:2].reshape(2, -1)})[0]
        outputs = [{"name": name, "unit": "1"} for name in parameters["output_variables"]]
        model = ArtifactRef.from_local_file("parent-copy", model_path, kind="model", format="onnx", version="v1",
            metadata={"contract_id": "online-model-reference-v1", "coordinate_frame": "synthetic", "outputs": outputs}).to_dict()
        common = {"window_id": "window", "sample_ids": ["candidatetrain0", "candidatetrain1"],
            "outputs": outputs, "coordinate_frame": "synthetic", "time_origin": "2026-10-01T00:00:00Z", "time_unit": "s"}
        obs_path, labels_path = tmp_path / "observation.npz", tmp_path / "labels.npz"
        np.savez(obs_path, predictions=predictions, times_seconds=np.array([0., 1.]), error_scales=np.ones(2))
        np.savez(labels_path, targets=candidate_arrays["train_targets"][:2], times_seconds=np.array([0., 1.]))
        observation = {"model": model, "runtime_hours": 10,
            "observations": ArtifactRef.from_local_file("obs", obs_path, kind="dataset", format="npz", version="v1", metadata={**common,
                "contract_id": "online-observation-window-v1", "model": {k: model[k] for k in ("artifact_id", "version", "checksum")},
                "scale_reference": {"reference_id": "fixture", "version": "v1"}}).to_dict(),
            "labels": ArtifactRef.from_local_file("labels", labels_path, kind="dataset", format="npz", version="v1", metadata={**common,
                "contract_id": "online-label-window-v1", "label_source": "synthetic"}).to_dict()}
        inputs_path = tmp_path / "inputs.npz"
        np.savez(inputs_path, grids=candidate_arrays["train_grids"][:2])
        cnn_inputs = ArtifactRef.from_local_file("inputs", inputs_path, kind="dataset", format="npz", version="v1",
            metadata={"contract_id": "online-cnn-input-window-v1", "namespace": "synthetic-fixture", "window_id": "window",
                      "sample_ids": common["sample_ids"], "input_variables": parameters["input_variables"]}).to_dict()
        body = {"observation": observation, "candidate": candidate, "observation_namespace": "synthetic-fixture",
                "cnn_inputs": cnn_inputs}
        if with_drift:
            from tests.service.online_drift_review_cases import attach_drift

            attach_drift(body, arrays, parameters, tmp_path)
        response = client.post(f"/online-observations/parents/{job_id}/candidate-review", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "review_required", report
        assert report["candidate_validation"]["eligible"]
        assert report["numeric_mapping"]["float32_inputs_labels_equal"]
        assert report["numeric_mapping"]["parent_prediction_reproduced"]
        assert report["declared_evidence"]["parent_history"] == "fresh_parent_declarations_checked"
        assert not report["execution_authorized"] and report["created_jobs"] == 0
        assert not report["observation"]["prediction_model_execution_verified"]
        assert len(client.get("/jobs").json()["jobs"]) == 1
        if admission in ("drift_retry", "drift_cancel"):
            drift_report = report["input_drift"]["binding_report"]["drift_report"]
            assert drift_report["status"] == "threshold_exceeded"
            assert drift_report["metrics"]["maximum_distance"] == 1.
            assert not report["execution_authorized"]
        if admission:
            url = f"/online-observations/parents/{job_id}/candidates"
            submit = {"review": body, "expected_review_sha256": report["review_identity_sha256"],
                      "acknowledge_unverified_provenance": True}
            if isinstance(admission, str) and admission != "drift":
                from tests.service.online_candidate_lifecycle_cases import (
                    assert_cancel_case,
                    assert_retry_case,
                    assert_source_race_case,
                )

                action = {"race": assert_source_race_case, "retry": assert_retry_case, "cancel": assert_cancel_case}[
                    admission.replace("drift_", "", 1)]
                action(client, job_id, url, submit, tmp_path, monkeypatch)
                return
            if admission == "drift":
                from tests.service.online_drift_review_cases import assert_drift_refusals

                assert_drift_refusals(client, job_id, url, submit, tmp_path, monkeypatch)
            for acknowledgement in (False, 1, "true"):
                bad = {**submit, "acknowledge_unverified_provenance": acknowledgement}
                assert client.post(url, json=bad).status_code == 422
            changed = {**submit, "expected_review_sha256": "0" * 64}
            refusal = client.post(url, json=changed)
            assert refusal.status_code == 409, refusal.text
            assert refusal.json()["error"]["code"] == "ONLINE_CANDIDATE_REVIEW_CHANGED"
            assert len(client.get("/jobs").json()["jobs"]) == 1
            accepted = client.post(url, json=submit)
            assert accepted.status_code == 202, accepted.text
            candidate_id = accepted.json()["job_id"]
            assert _wait(client, candidate_id)["status"] == "succeeded"
            saved = client.app.state.manager.require_order_snapshot(candidate_id)
            receipt = saved["data_bindings"]["cnn.training_data"]["metadata"]["online_review_receipt"]
            assert receipt["review_sha256"] == report["review_identity_sha256"]
            assert receipt["scope"] == "audit_only_not_authorization" and not receipt["auto_publish"]
            replay = client.post(url, json=submit)
            assert replay.status_code == 202, replay.text
            assert replay.json()["job_id"] == candidate_id and replay.json()["idempotent_replay"]
            assert len(client.get("/jobs").json()["jobs"]) == 2
            assert client.get(f"/jobs/{job_id}/model").content == model_path.read_bytes()
            if admission == "drift":
                assert receipt["input_drift"] == report["input_drift"]
                assert receipt["input_drift"]["parent_binding"]["verified"]
                assert not receipt["input_drift"]["execution_authorized"]
                return
            next_request = copy.deepcopy(body)
            next_arrays = {k: value + .2 if k.endswith("targets") else value for k, value in candidate_arrays.items()}
            next_request["candidate"]["artifact"] = ref("next", next_arrays)
            next_request["candidate"]["idempotency_key"] = "next-online"
            child_model = tmp_path / "child.onnx"
            child_model.write_bytes(client.get(f"/jobs/{candidate_id}/model").content)
            next_request["observation"]["model"]["uri"] = child_model.as_uri()
            next_request["observation"]["model"]["checksum"] = "sha256:" + hashlib.sha256(child_model.read_bytes()).hexdigest()
            next_request["observation"]["observations"]["metadata"]["model"]["checksum"] = next_request["observation"]["model"]["checksum"]
            for role in ("observations", "labels"):
                next_request["observation"][role]["metadata"]["sample_ids"] = ["nexttrain0", "nexttrain1"]
            child_session = ort.InferenceSession(str(child_model), sess_options=options, providers=["CPUExecutionProvider"])
            child_predictions = child_session.run(None, {child_session.get_inputs()[0].name: arrays["train_grids"][:2].reshape(2, -1)})[0]
            child_observation_path, child_labels_path = tmp_path / "child-observation.npz", tmp_path / "child-labels.npz"
            np.savez(child_observation_path, predictions=child_predictions, times_seconds=np.array([0., 1.]), error_scales=np.ones(2))
            np.savez(child_labels_path, targets=next_arrays["train_targets"][:2], times_seconds=np.array([0., 1.]))
            for role, file in (("observations", child_observation_path), ("labels", child_labels_path)):
                next_request["observation"][role] = ArtifactRef.from_local_file("next-" + role, file, kind="dataset", format="npz",
                    version="v1", metadata=next_request["observation"][role]["metadata"]).to_dict()
            next_request["cnn_inputs"]["artifact_id"] = "next-inputs"
            next_request["cnn_inputs"]["metadata"]["sample_ids"] = ["nexttrain0", "nexttrain1"]
            child_review = client.post(f"/online-observations/parents/{candidate_id}/candidate-review", json=next_request)
            assert child_review.status_code == 200, child_review.text
            assert child_review.json()["status"] == "review_required", child_review.text
            history = child_review.json()["parent_history"]
            assert history["complete_declared_history"] and len(history["entries"]) == 2
            assert not child_review.json()["declared_evidence"]["numeric_input_label_equivalence_verified"]
            assert child_review.json()["numeric_mapping"]["float32_inputs_labels_equal"]
            assert len(client.get("/jobs").json()["jobs"]) == 2
            return
        assert client.get(f"/jobs/{job_id}/model").content == model_path.read_bytes()
        from dsnnml.service import online_candidate_review as review_module

        without_inputs = copy.deepcopy(body)
        without_inputs.pop("cnn_inputs")
        response = client.post(f"/online-observations/parents/{job_id}/candidate-review", json=without_inputs)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "insufficient_numeric_evidence"
        assert not response.json()["numeric_mapping"]["float32_inputs_labels_equal"]

        missing_labels = copy.deepcopy(body)
        missing_labels["observation"]["labels"] = None
        with monkeypatch.context() as patcher:
            patcher.setattr(review_module, "candidate_validation_report", lambda *a, **kw: pytest.fail("unlabelled window dispatched preflight"))
            response = client.post(f"/online-observations/parents/{job_id}/candidate-review", json=missing_labels)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "awaiting_labels"
        assert response.json()["candidate_validation"] is None

        bad = copy.deepcopy(body)
        bad["observation_namespace"] = "wrong"
        assert client.post(f"/online-observations/parents/{job_id}/candidate-review", json=bad).status_code == 422

        order_path = tmp_path / "jobs" / job_id / "order.json"
        original = order_path.read_bytes()
        def change_parent(*a, **kw):
            order_path.write_bytes(original + b" ")
            return {"eligible": True}
        try:
            with monkeypatch.context() as patcher:
                patcher.setattr(review_module, "candidate_validation_report", change_parent)
                response = client.post(f"/online-observations/parents/{job_id}/candidate-review", json=body)
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "ONLINE_PARENT_CHANGED"
        finally:
            order_path.write_bytes(original)
        assert len(client.get("/jobs").json()["jobs"]) == 1
