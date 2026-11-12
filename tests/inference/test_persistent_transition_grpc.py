"""Two real CLI processes with explicit durable dual-session configuration."""

import sqlite3
import subprocess

import grpc
import pytest

from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference.transition_store import TransitionCheckpointStore
from scripts.run_inference_switch_example import _model
from scripts.serve_inference import main
from tests.inference.test_registry_grpc_restart import command, running


def test_cli_restart_restores_response_state_and_closed_tombstone(tmp_path):
    models, transitions = tmp_path / "models", tmp_path / "transitions"
    high, low = tmp_path / "high.onnx", tmp_path / "low.onnx"
    _model(high, 1)
    _model(low, 10)
    with running(models, ("high", high), ("low", low), transition_dir=transitions) as stub:
        registered = {item.model_id: item for item in stub.ListModels(pb.Empty(), timeout=5).models}
        def ref(name):
            return dict(model_id=name, model_sha256=registered[name].model_sha256,
                        input_names=["x"], input_units=["1"], output_names=["y"], output_units=["1"])
        created = stub.CreateTransition(pb.CreateTransitionRequest(high=ref("high"), low=ref("low"),
            window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"), timeout=5)
        identity = created.transition_id
        request = pb.TransitionStepRequest(transition_id=identity, inputs=[0.], expected_step=0, time_value=0.)
        response = stub.StepTransition(request, timeout=5).SerializeToString()
    # Test helper terminates only its owned child after a completed response.
    with running(models, transition_dir=transitions) as stub:
        assert stub.GetTransition(pb.TransitionRef(transition_id=identity), timeout=5).next_step == 1
        assert stub.StepTransition(request, timeout=5).SerializeToString() == response
        request.expected_step, request.time_value = 1, .5
        assert list(stub.StepTransition(request, timeout=5).outputs) == [5.5]
        assert stub.CloseTransition(pb.TransitionRef(transition_id=identity), timeout=5).ok
    assert TransitionCheckpointStore(transitions).read(identity)["status"] == "closed"
    with running(models, transition_dir=transitions) as stub:
        with pytest.raises(grpc.RpcError) as caught:
            stub.GetTransition(pb.TransitionRef(transition_id=identity), timeout=5)
        assert caught.value.code() == grpc.StatusCode.NOT_FOUND


def test_cli_requires_registry_and_rejects_corrupt_record_before_listening(tmp_path):
    assert main(["--transition-dir", str(tmp_path / "not-created")]) == 2
    assert not (tmp_path / "not-created").exists()
    for model_path in (tmp_path / "same", tmp_path / "same/nested"):
        assert main(["--transition-dir", str(tmp_path / "same"), "--registry-dir", str(model_path)]) == 2
    assert not (tmp_path / "same").exists()
    transitions = tmp_path / "transitions"
    store = TransitionCheckpointStore(transitions)
    store.save("a" * 32, {"invalid": "not a controller snapshot"})
    with sqlite3.connect(str(store.path)) as connection:
        connection.execute("UPDATE transitions SET digest='corrupt'")
    process = subprocess.run(command(tmp_path / "models", transition_dir=transitions),
                             capture_output=True, timeout=30)
    assert process.returncode == 2
    assert b"127.0.0.1:" not in process.stdout + process.stderr
