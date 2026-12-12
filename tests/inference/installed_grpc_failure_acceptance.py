"""Real gRPC cancellation and owned-process commit barriers; no pytest/training."""

import hashlib
import json
import multiprocessing
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import grpc

from dsnnml.inference import InferenceEngine
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import InferenceServicer, create_server
from dsnnml.inference.transition_store import TransitionCheckpointStore
from tests.inference.grpc_cli_support import running
from tests.inference.session_samples import register
from tests.inference.transition_fault_support import _serve_at_commit, _serve_before_commit


def _inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def _setup(root, *, persistent=False):
    root.mkdir()
    engine = InferenceEngine(registry_dir=root / "models") if persistent else InferenceEngine()
    refs = []
    for name, increment in (("high", 1.), ("low", 10.)):
        info = register(engine, root, name, increment)
        refs.append(dict(model_id=name, model_sha256=info.model_sha256, input_names=["x"],
                         input_units=["1"], output_names=["y"], output_units=["1"]))
    return engine, refs


def _create(stub, refs):
    return stub.CreateTransition(pb.CreateTransitionRequest(high=refs[0], low=refs[1],
        window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"), timeout=5)


def _refused(call, *, code=None):
    try:
        call()
    except grpc.RpcError as error:
        if code is not None:
            assert error.code() == code
        return error.code().name
    raise AssertionError("expected real RPC failure")


def verify_cancel(root, mode):
    assert mode in {"cancel", "stop"}
    engine, refs = _setup(root)
    originals = _inventory(root)
    canceled, entered, release = Event(), Event(), Event()
    original_rpc = InferenceServicer.StepTransition

    def observed(self, request, context):
        if request.expected_step == 1:
            context.add_callback(canceled.set)
        return original_rpc(self, request, context)

    with patch.object(InferenceServicer, "StepTransition", observed):
        server = create_server(engine, port=0, host="127.0.0.1")
        server.start()
        try:
            with grpc.insecure_channel("127.0.0.1:" + str(server._port)) as channel:
                stub = rpc.InferenceServiceStub(channel)
                info = _create(stub, refs)
                request = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.], time_value=0., expected_step=0)
                assert list(stub.StepTransition(request, timeout=5).outputs) == [0.]
                original = engine._models["low"]["session"]

                def paused(*args):
                    entered.set()
                    assert release.wait(5)
                    return original.run(*args)

                engine._models["low"]["session"] = SimpleNamespace(run=paused)
                request.time_value, request.expected_step = .5, 1
                pending = stub.StepTransition.future(request, timeout=10)
                assert entered.wait(5)
                if mode == "cancel":
                    assert pending.cancel()
                    try:
                        pending.result()
                    except grpc.FutureCancelledError:
                        status = "FutureCancelledError"
                    else:
                        raise AssertionError("canceled future succeeded")
                else:
                    stopped = server.stop(0)
                    assert not stopped.is_set()
                    status = _refused(lambda: pending.result(timeout=5))
                assert canceled.wait(5)
                release.set()
                if mode == "cancel":
                    current = stub.GetTransition(pb.TransitionRef(transition_id=info.transition_id), timeout=5)
                    assert current.next_step == 1 and current.last_time == 0.
                    engine._models["low"]["session"] = original
                    assert list(stub.StepTransition(request, timeout=5).outputs) == [5.5]
                else:
                    assert stopped.wait(5)
                    assert not engine._sessions
        finally:
            release.set()
            assert server.stop(0).wait(5)
    assert _inventory(root) == originals
    return dict(mode=mode, status=status, canceled_before_native_return=True,
                retry_without_double_advance=mode == "cancel", stopped_sessions_released=mode == "stop")


def verify_crash(root, mode):
    assert mode in {"uncommitted", "committed"}
    _, refs = _setup(root, persistent=True)
    models, transitions = root / "models", root / "transitions"
    originals = _inventory(models)
    source_bytes = {name: (root / (name + ".onnx")).read_bytes() for name in ("high", "low")}
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_serve_before_commit if mode == "uncommitted" else _serve_at_commit,
        args=(str(models), str(transitions), child))
    process.start()
    child.close()
    channel = None
    try:
        assert parent.poll(20), "owned server did not become ready"
        kind, port = parent.recv()
        assert kind == "ready"
        channel = grpc.insecure_channel("127.0.0.1:" + str(port))
        stub = rpc.InferenceServiceStub(channel)
        created = _create(stub, refs)
        identity = created.transition_id
        first = pb.TransitionStepRequest(transition_id=identity, inputs=[0.], expected_step=0, time_value=0.)
        second = pb.TransitionStepRequest(transition_id=identity, inputs=[0.], expected_step=1, time_value=.5)
        first_bytes = None
        if mode == "uncommitted":
            response = stub.StepTransition(first, timeout=5)
            assert list(response.outputs) == [0.]
            first_bytes = response.SerializeToString()
        pending = stub.StepTransition.future(second if mode == "uncommitted" else first, timeout=30)
        assert parent.poll(10), "owned child did not reach commit barrier"
        barrier = parent.recv()
        assert barrier == (("write_uncommitted", identity, True) if mode == "uncommitted" else ("committed", identity))
        assert not pending.done(), "response escaped blocked storage operation"
        # Opening this store initializes schema in a write transaction. Never
        # do that while the uncommitted fault deliberately owns the write lock;
        # the earlier complete RPC is already the independent prefix witness.
        saved = TransitionCheckpointStore(transitions).read(identity) if mode == "committed" else None
        if saved is not None:
            assert saved["payload"]["next_step"] == 1
        process.terminate()  # Only this verifier's newly spawned child.
        process.join(timeout=10)
        assert not process.is_alive() and process.exitcode not in (None, 0)
        exit_code = process.exitcode
        rpc_error = _refused(lambda: pending.result(timeout=5))
    finally:
        if channel is not None:
            channel.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive()
        process.close()
        parent.close()
    reference = pb.TransitionRef(transition_id=identity)
    with running(models, transition_dir=transitions) as stub:
        assert stub.GetTransition(reference, timeout=5).next_step == 1
        replay = stub.StepTransition(first, timeout=5)
        assert list(replay.outputs) == [0.]
        if saved is not None:
            assert replay.high.latency_us == saved["payload"]["last_response"]["high"]["latency_us"]
            assert replay.low.latency_us == saved["payload"]["last_response"]["low"]["latency_us"]
        if first_bytes is not None:
            assert replay.SerializeToString() == first_bytes
        assert stub.GetTransition(reference, timeout=5).next_step == 1
        recovered = stub.StepTransition(second, timeout=5)
        assert list(recovered.outputs) == [5.5]
        assert recovered.high.model_sha256 == refs[0]["model_sha256"]
        assert recovered.low.model_sha256 == refs[1]["model_sha256"]
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        assert stub.StepTransition(second, timeout=5).SerializeToString() == recovered.SerializeToString()
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        changed = pb.TransitionStepRequest(transition_id=identity, inputs=[1.], expected_step=1, time_value=.5)
        _refused(lambda: stub.StepTransition(changed, timeout=5), code=grpc.StatusCode.FAILED_PRECONDITION)
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        following = pb.TransitionStepRequest(transition_id=identity, inputs=[0.], expected_step=2, time_value=1.)
        assert list(stub.StepTransition(following, timeout=5).outputs) == [20.]
        assert stub.CloseTransition(reference, timeout=5).ok
    with running(models, transition_dir=transitions) as stub:
        _refused(lambda: stub.GetTransition(reference, timeout=5), code=grpc.StatusCode.NOT_FOUND)
    assert _inventory(models) == originals
    assert {name: (root / (name + ".onnx")).read_bytes() for name in source_bytes} == source_bytes
    return dict(mode=mode, child_exit_code=exit_code, pending_rpc_error=rpc_error,
                barrier=list(barrier), restored_next_step=1, resumed_values=[0., 5.5, 20.],
                models_unchanged=True, replay_and_conflict_do_not_advance=True, closed_tombstone_restored=True)


def verify(output):
    output.mkdir()
    report = dict(status="failed", training=False, production_approved=False, cases=[])
    try:
        for mode in ("cancel", "stop"):
            report["cases"].append(verify_cancel(output / mode, mode))
        for mode in ("uncommitted", "committed"):
            report["cases"].append(verify_crash(output / mode, mode))
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    return report
