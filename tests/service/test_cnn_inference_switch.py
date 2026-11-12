"""Real production CNN exports through versioned gRPC; two one-epoch CPU runs per dimension."""

import hashlib

import grpc
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.inference import InferenceEngine
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as pb_grpc
from dsnnml.inference.grpc_server import create_server
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _dataset, _request, _wait


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_production_cnn_physical_delivery_switch_and_rollback(tmp_path, dimension):
    path = tmp_path / "data.npz"
    if dimension == 2:
        arrays = _dataset(path)
    else:
        from scripts.generate_cnn_nd_samples import arrays as nd_arrays

        arrays = nd_arrays(dimension)
        np.savez_compressed(path, **arrays)
    request = _request(path)
    if dimension != 2:
        from scripts.generate_cnn_nd_samples import parameters

        request["recipe_snapshot"]["nodes"][0]["parameters"] = parameters(dimension)
    params = request["recipe_snapshot"]["nodes"][0]["parameters"]
    params["epochs"] = 1
    engine = InferenceEngine()
    versions, predictions = [], []
    # Physical grids remain unnormalized; C-order is over channel then spatial axes.
    grids = arrays["test_grids"]
    flat = grids.reshape(len(grids), -1, order="C")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for index in (1, 2):
            params["seed"] = 70 + index
            submitted = client.post("/production-orders", json=request)
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["job_id"]
            status = _wait(client, job_id)
            assert status["status"] == "succeeded", status
            model_response = client.get(f"/jobs/{job_id}/model")
            card_response = client.get(f"/jobs/{job_id}/card")
            assert model_response.status_code == card_response.status_code == 200
            card = card_response.json()
            assert card["extra"]["input_shape"] == [None, *grids.shape[1:]]
            assert card["extra"]["onnx_input_shape"] == [None, flat.shape[1]]
            assert card["extra"]["flatten_order"] == {1: "NCL_C_order", 2: "NCHW_C_order", 3: "NCDHW_C_order"}[dimension]
            assert card["input_variables"] == params["input_variables"]
            assert card["output_variables"] == params["output_variables"]
            model_path = tmp_path / ("v" + str(index) + ".onnx")
            model_path.write_bytes(model_response.content)
            model = engine.register_model("v" + str(index), str(model_path))
            assert model.kind == "stateless" and model.input_dim == flat.shape[1]
            assert model.model_sha256 == hashlib.sha256(model_response.content).hexdigest()
            values, _ = engine.predict(model.model_id, flat)
            for column, variable in enumerate(params["output_variables"]):
                residual = values[:, column].astype(np.float64) - arrays["test_targets"][:, column]
                rmse = float(np.sqrt(np.mean(residual ** 2)))
                assert rmse == pytest.approx(card["evaluation"]["per_variable"][variable]["rmse"], rel=1e-5, abs=1e-5)
            versions.append(model)
            predictions.append(values)
        assert len(client.get("/jobs").json()["jobs"]) == 2
    assert versions[0].model_sha256 != versions[1].model_sha256

    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    channel = grpc.insecure_channel("127.0.0.1:" + str(server._port))
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        stub = pb_grpc.InferenceServiceStub(channel)
        for model, expected in zip(versions, predictions):
            response = stub.Predict(pb.PredictRequest(model_id=model.model_id,
                inputs=flat.reshape(-1).tolist(), batch=len(flat)), timeout=10)
            np.testing.assert_allclose(np.array(response.outputs).reshape(expected.shape), expected, rtol=1e-5, atol=1e-5)
        session = stub.CreateSession(pb.CreateSessionRequest(model_id=versions[0].model_id), timeout=10)

        def step(info, expected):
            response = stub.Step(pb.StepRequest(session_id=info.session_id, inputs=flat[0].tolist(),
                expected_revision=info.binding_revision, expected_model_sha256=info.model_sha256), timeout=10)
            assert response.model_sha256 == info.model_sha256
            assert response.binding_revision == info.binding_revision
            np.testing.assert_allclose(response.outputs, expected[0], rtol=1e-5, atol=1e-5)

        step(session, predictions[0])
        target = versions[1]
        switched = stub.SwitchSession(pb.SwitchSessionRequest(session_id=session.session_id,
            target_model_id=target.model_id, expected_revision=session.binding_revision,
            expected_model_sha256=session.model_sha256, target_model_sha256=target.model_sha256,
            state_policy="reset"), timeout=10)
        step(switched, predictions[1])
        restored = stub.RollbackSession(pb.RollbackSessionRequest(session_id=session.session_id,
            expected_revision=switched.binding_revision, expected_model_sha256=switched.model_sha256,
            state_policy="restore_snapshot"), timeout=10)
        assert restored.binding_revision == 3 and restored.model_id == session.model_id
        step(restored, predictions[0])
        assert stub.CloseSession(pb.SessionRef(session_id=session.session_id), timeout=10).ok
    finally:
        channel.close()
        server.stop(grace=None).wait(timeout=10)
