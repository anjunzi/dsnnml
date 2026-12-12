"""Fourteen real gRPC methods against retained trained models; no training.

Only new copied assets/registries are changed. Ordinary sessions are ephemeral;
explicit transition checkpoints survive process restart. No pytest dependency.
"""

import hashlib
import json
import shutil

import grpc
import numpy as np
import onnxruntime as ort

from dsnnml.inference import inference_pb2 as pb
from tests.inference.grpc_cli_support import running


def recurrent_outputs(path, rows):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    states = {item.name: np.zeros([d if isinstance(d, int) else 1 for d in item.shape], dtype=np.float32)
              for item in session.get_inputs() if item.name.startswith(("h_", "c_"))}
    data_name = next(item.name for item in session.get_inputs() if item.name not in states)
    state_names = {name + "_new" for name in states}
    output_name = next(item.name for item in session.get_outputs() if item.name not in state_names)
    results = []
    for row in rows:
        raw = session.run(None, dict(states, **{data_name: np.asarray([row], dtype=np.float32)}))
        outputs = dict(zip([item.name for item in session.get_outputs()], raw))
        results.append(outputs[output_name].reshape(-1))
        states = {name: outputs[name + "_new"] for name in states}
    return np.asarray(results, dtype=np.float64)


def verify(output, *, high_path, low_path, graph_path):
    output.mkdir()
    sources = {"high": high_path, "low": low_path, "graph": graph_path}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    assert hashes["high"] != hashes["low"], "use distinct trained LSTM versions"
    copies = {}
    for name, path in sources.items():
        copies[name] = output / (name + ".onnx")
        shutil.copyfile(path, copies[name])
    models, transitions = output / "models", output / "transitions"
    report = dict(status="failed", training_performed=False, production_approved=False,
                  source_sha256=hashes, rpc_trace=[], checks=[])

    def call(stub, method, request, expected_error=None):
        try:
            response = getattr(stub, method)(request, timeout=10)
        except grpc.RpcError as error:
            report["rpc_trace"].append(dict(method=method, status=error.code().name))
            assert error.code() == expected_error, (method, error.code())
            return None
        assert expected_error is None, "expected RPC refusal"
        report["rpc_trace"].append(dict(method=method, status="OK"))
        return response

    try:
        rows = np.asarray([[.1] * 7, [.2] * 7, [.3] * 7, [.4] * 7], dtype=np.float32)
        expected = {name: recurrent_outputs(copies[name], rows) for name in ("high", "low")}
        refs = [dict(model_id=name, model_sha256=hashes[name], input_names=["x" + str(i) for i in range(7)],
                     input_units=["1"] * 7, output_names=["y" + str(i) for i in range(3)], output_units=["1"] * 3)
                for name in ("high", "low")]

        def check_transition(stub, identity, index):
            times = (0., .25, 1., 2.)
            request = pb.TransitionStepRequest(transition_id=identity, inputs=rows[index],
                                              time_value=times[index], expected_step=index)
            result = call(stub, "StepTransition", request)
            tau = min(1., max(0., times[index]))
            weight = 1 - (6 * tau**5 - 15 * tau**4 + 10 * tau**3)
            for side, name in ((result.high, "high"), (result.low, "low")):
                assert side.model_sha256 == hashes[name]
                np.testing.assert_allclose(side.outputs, expected[name][index], rtol=1e-6, atol=1e-5)
            np.testing.assert_allclose(result.outputs, weight * expected["high"][index] +
                                       (1 - weight) * expected["low"][index], rtol=1e-6, atol=1e-5)
            assert result.completed_step == index
            return request, result

        with running(models, *copies.items(), transition_dir=transitions) as stub:
            listing = call(stub, "ListModels", pb.Empty())
            assert {item.model_id: item.model_sha256 for item in listing.models} == hashes
            call(stub, "CreateSession", pb.CreateSessionRequest(model_id="missing"), grpc.StatusCode.NOT_FOUND)
            current = call(stub, "CreateSession", pb.CreateSessionRequest(model_id="high"))
            ref = pb.SessionRef(session_id=current.session_id)
            assert call(stub, "GetSession", ref) == current
            for invalid in ([float("nan")] * 7, [1.] * 8):
                call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=invalid),
                     grpc.StatusCode.INVALID_ARGUMENT)
            assert call(stub, "GetStats", ref).count == 0
            for index in (0, 1):
                result = call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=rows[index],
                    expected_revision=current.binding_revision, expected_model_sha256=current.model_sha256))
                np.testing.assert_allclose(result.outputs, expected["high"][index], rtol=1e-6, atol=1e-5)
            switched = call(stub, "SwitchSession", pb.SwitchSessionRequest(session_id=current.session_id,
                target_model_id="low", expected_revision=current.binding_revision,
                expected_model_sha256=current.model_sha256, target_model_sha256=hashes["low"], state_policy="reset"))
            assert switched.binding_revision == 2 and switched.rollback_model_id == "high"
            call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=rows[0],
                expected_revision=1, expected_model_sha256=hashes["high"]), grpc.StatusCode.FAILED_PRECONDITION)
            assert call(stub, "GetStats", ref).count == 0
            result = call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=rows[0]))
            np.testing.assert_allclose(result.outputs, expected["low"][0], rtol=1e-6, atol=1e-5)
            restored = call(stub, "RollbackSession", pb.RollbackSessionRequest(session_id=current.session_id,
                expected_revision=2, expected_model_sha256=hashes["low"], state_policy="restore_snapshot"))
            assert restored.binding_revision == 3 and not restored.rollback_model_id
            result = call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=rows[2]))
            np.testing.assert_allclose(result.outputs, expected["high"][2], rtol=1e-6, atol=1e-5)
            reset = call(stub, "ResetSession", ref)
            assert reset.model_sha256 == hashes["high"] and reset.binding_revision == 3
            result = call(stub, "Step", pb.StepRequest(session_id=current.session_id, inputs=rows[0]))
            np.testing.assert_allclose(result.outputs, expected["high"][0], rtol=1e-6, atol=1e-5)
            assert call(stub, "CloseSession", ref).ok
            call(stub, "GetSession", ref, grpc.StatusCode.NOT_FOUND)
            ephemeral = call(stub, "CreateSession", pb.CreateSessionRequest(model_id="low"))
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            graph = ort.InferenceSession(str(copies["graph"]), options, providers=["CPUExecutionProvider"])
            values = np.asarray([[.1, .2, .3, .4]] * 4, dtype=np.float32)
            for batch in (1, 2, 4):
                result = call(stub, "Predict", pb.PredictRequest(model_id="graph", batch=batch,
                    inputs=values[:batch].reshape(-1)))
                reference = graph.run(None, {graph.get_inputs()[0].name: values[:batch]})[0]
                assert result.batch == batch
                np.testing.assert_allclose(result.outputs, reference.reshape(-1), rtol=1e-6, atol=1e-5)
            report["checks"].append("ordinary_session_switch_rollback_reset_errors_and_graph_batch1_2_4")
            transition = call(stub, "CreateTransition", pb.CreateTransitionRequest(high=refs[0], low=refs[1],
                window=dict(t_start=0., t_end=1., smoothness="c2"), initial_state_policy="zero"))
            for index in (0, 1):
                last_request, last_response = check_transition(stub, transition.transition_id, index)
            transition_ref = pb.TransitionRef(transition_id=transition.transition_id)
            assert call(stub, "GetTransition", transition_ref).next_step == 2
        # Only new source copies become unavailable; originals and registered bytes remain intact.
        for path in copies.values():
            path.rename(path.with_suffix(".retained"))
        with running(models, transition_dir=transitions) as stub:
            assert {item.model_id: item.model_sha256 for item in call(stub, "ListModels", pb.Empty()).models} == hashes
            call(stub, "GetSession", pb.SessionRef(session_id=ephemeral.session_id), grpc.StatusCode.NOT_FOUND)
            assert call(stub, "GetTransition", transition_ref).next_step == 2
            assert call(stub, "StepTransition", last_request).SerializeToString() == last_response.SerializeToString()
            changed = pb.TransitionStepRequest()
            changed.CopyFrom(last_request)
            changed.inputs[0] += 1
            call(stub, "StepTransition", changed, grpc.StatusCode.FAILED_PRECONDITION)
            assert call(stub, "GetTransition", transition_ref).next_step == 2
            for index in (2, 3):
                check_transition(stub, transition.transition_id, index)
            assert call(stub, "CloseTransition", transition_ref).ok
        with running(models, transition_dir=transitions) as stub:
            call(stub, "GetTransition", transition_ref, grpc.StatusCode.NOT_FOUND)
        report["checks"].append("three_real_CLI_lifetimes_registry_restore_dual_state_replay_conflict_and_closed_tombstone")
        assert {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()} == hashes
        covered = sorted({item["method"] for item in report["rpc_trace"] if item["status"] == "OK"})
        expected_methods = sorted(method.name for method in pb.DESCRIPTOR.services_by_name["InferenceService"].methods)
        assert covered == expected_methods
        report.update(status="passed", covered_methods=covered, method_count=len(covered), source_bytes_unchanged=True)
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    return report
