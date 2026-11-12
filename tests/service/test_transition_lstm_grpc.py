"""Two minimal CPU fits; independent recurrent ORT reference for dual gRPC."""

import hashlib

import grpc
import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient

from dsnnml.inference import InferenceEngine
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import create_server
from dsnnml.service.app import create_app
from tests.inference.test_registry_grpc_restart import running
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_snapshot_api import _request, _submit


def independent_outputs(raw, rows):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    states = {item.name: np.zeros([dim if isinstance(dim, int) else 1 for dim in item.shape],
                                 dtype=np.float32)
              for item in session.get_inputs() if item.name.startswith(("h_", "c_"))}
    data_name = next(item.name for item in session.get_inputs() if item.name not in states)
    state_outputs = {name + "_new" for name in states}
    output_name = next(item.name for item in session.get_outputs() if item.name not in state_outputs)
    results = []
    for row in rows:
        outputs = dict(zip([item.name for item in session.get_outputs()],
                           session.run(None, dict(states, **{data_name: np.asarray([row], dtype=np.float32)}))))
        results.append(outputs[output_name].reshape(-1))
        states = {name: outputs[name + "_new"] for name in states}
    return np.asarray(results, dtype=np.float64)


def test_trained_preset_and_designed_lstm_dual_grpc(tmp_path):
    jobs = tmp_path / "jobs"
    rows = [[100., 2.], [101., 2.1], [99., 1.9], [102., 2.2]]
    times = [0., .25, 1., 2.]
    models, transitions = tmp_path / "models", tmp_path / "transitions"
    engine, refs, expected, originals = InferenceEngine(registry_dir=models), [], [], []
    with TestClient(create_app(jobs_dir=jobs)) as client:
        for index, factory in enumerate((_request, designed_request)):
            root = tmp_path / str(index)
            root.mkdir()
            body = factory(root, seed=19 + index)
            body["device"] = "cpu"
            assert body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] == 2
            job, result = _submit(client, body)
            response = client.get(f"/jobs/{job}/model")
            assert response.status_code == 200
            path = jobs / job / "onnx" / "blackbox_step.onnx"
            raw = path.read_bytes()
            assert response.content == raw
            model_id = "trained-" + str(index)
            info = engine.register_model(model_id, str(path))
            assert info.kind == "stateful_step"
            refs.append(dict(model_id=model_id, model_sha256=hashlib.sha256(raw).hexdigest(),
                             input_names=["speed", "fuel"], input_units=["1", "1"],
                             output_names=["thrust"], output_units=["1"]))
            expected.append(independent_outputs(raw, rows))
            originals.append((job, path, raw, result["summary"]))
        def step_and_check(stub, identity, index):
            row, time_value = rows[index], times[index]
            request = pb.TransitionStepRequest(transition_id=identity, inputs=row,
                                               time_value=time_value, expected_step=index)
            result = stub.StepTransition(request, timeout=5)
            tau = min(1., max(0., time_value))
            weight = 1 - (6 * tau ** 5 - 15 * tau ** 4 + 10 * tau ** 3)
            mixed = weight * expected[0][index] + (1 - weight) * expected[1][index]
            for side, reference, outputs in ((result.high, refs[0], expected[0]),
                                              (result.low, refs[1], expected[1])):
                assert side.model_sha256 == reference["model_sha256"]
                np.testing.assert_allclose(side.outputs, outputs[index], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(result.outputs, mixed, rtol=1e-6, atol=1e-6)
            assert result.completed_step == index
            return request, result

        server = create_server(engine, port=0, host="127.0.0.1", transition_dir=transitions)
        server.start()
        try:
            with grpc.insecure_channel(f"127.0.0.1:{server._port}") as channel:
                stub = rpc.InferenceServiceStub(channel)
                info = stub.CreateTransition(pb.CreateTransitionRequest(
                    high=refs[0], low=refs[1], initial_state_policy="zero",
                    window=dict(t_start=0., t_end=1., smoothness="c2")), timeout=5)
                ref = pb.TransitionRef(transition_id=info.transition_id)
                for index in range(2):
                    last_request, last_result = step_and_check(stub, info.transition_id, index)
                assert stub.GetTransition(ref, timeout=5).next_step == 2
        finally:
            assert server.stop(0).wait(5)
        assert not engine._sessions
        # Fresh CLI process reconstructs models and all h/c state from disk.
        with running(models, transition_dir=transitions) as stub:
            current = stub.GetTransition(ref, timeout=5)
            assert current.next_step == 2 and current.last_time == .25
            replay = stub.StepTransition(last_request, timeout=5)
            assert replay.SerializeToString() == last_result.SerializeToString()
            for index in range(2, 4):
                step_and_check(stub, info.transition_id, index)
            current = stub.GetTransition(ref, timeout=5)
            assert current.next_step == 4 and current.last_time == 2.
            assert stub.CloseTransition(ref, timeout=5).ok
        for job, path, raw, summary in originals:
            assert path.read_bytes() == raw
            assert client.get(f"/jobs/{job}").json()["summary"] == summary
        assert len(client.get("/jobs").json()["jobs"]) == 2
