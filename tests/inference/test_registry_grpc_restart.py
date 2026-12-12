"""Real local CLI processes: durable models, intentionally ephemeral sessions."""

import hashlib
import os
import subprocess
from pathlib import Path

import grpc
import pytest

from dsnnml.inference import inference_pb2 as pb
from scripts.run_inference_switch_example import _model
from tests.inference.grpc_cli_support import command, running
from tests.inference.test_model_identity import model


def test_real_grpc_listener_ignores_native_bind_diagnostics(tmp_path, monkeypatch):
    """Native bind logs mention port zero before the actual ready endpoint."""
    monkeypatch.setenv("GRPC_TRACE", "api")
    with running(tmp_path / "registry") as stub:
        assert list(stub.ListModels(pb.Empty(), timeout=5).models) == []


def test_real_grpc_restart_and_corrupt_registry_refusal(tmp_path):
    root = tmp_path / "registry"
    old_path, new_path = tmp_path / "old.onnx", tmp_path / "new.onnx"
    _model(old_path, 1)
    _model(new_path, 10)
    flat_path = model(tmp_path / "flat.onnx", 7)
    expected = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                for key, path in (("old", old_path), ("new", new_path), ("flat", flat_path))}
    with running(root, ("old", old_path), ("new", new_path), ("flat", flat_path)) as stub:
        assert {m.model_id: m.model_sha256 for m in stub.ListModels(pb.Empty(), timeout=10).models} == expected
        session = stub.CreateSession(pb.CreateSessionRequest(model_id="old"), timeout=10)
        step = pb.StepRequest(session_id=session.session_id, inputs=[0])
        assert list(stub.Step(step, timeout=10).outputs) == [0]
        switched = stub.SwitchSession(pb.SwitchSessionRequest(session_id=session.session_id,
            target_model_id="new", expected_revision=session.binding_revision,
            expected_model_sha256=expected["old"], target_model_sha256=expected["new"], state_policy="reset"), timeout=10)
        assert switched.rollback_model_id == "old"
        assert list(stub.Step(step, timeout=10).outputs) == [0]
        assert list(stub.Step(step, timeout=10).outputs) == [10]
    for path in (old_path, new_path, flat_path):
        path.write_bytes(b"source no longer available")
    with running(root) as stub:
        assert {m.model_id: m.model_sha256 for m in stub.ListModels(pb.Empty(), timeout=10).models} == expected
        prediction = stub.Predict(pb.PredictRequest(model_id="flat", inputs=[0, 1], batch=2), timeout=10)
        assert list(prediction.outputs) == [7, 8]
        requests = [
            (stub.GetSession, pb.SessionRef(session_id=session.session_id)),
            (stub.Step, step),
            (stub.RollbackSession, pb.RollbackSessionRequest(session_id=session.session_id,
                expected_revision=switched.binding_revision, expected_model_sha256=expected["new"],
                state_policy="restore_snapshot")),
        ]
        for method, request in requests:
            with pytest.raises(grpc.RpcError) as exc:
                method(request, timeout=10)
            assert exc.value.code() == grpc.StatusCode.NOT_FOUND
        fresh = stub.CreateSession(pb.CreateSessionRequest(model_id="new"), timeout=10)
        assert fresh.binding_revision == 1 and fresh.rollback_model_id == ""
        assert fresh.session_id != session.session_id
        value = stub.Step(pb.StepRequest(session_id=fresh.session_id, inputs=[0],
            expected_revision=1, expected_model_sha256=expected["new"]), timeout=10)
        assert list(value.outputs) == [0] and value.model_sha256 == expected["new"]
    (root / hashlib.sha256(b"old").hexdigest() / "model.onnx").write_bytes(b"corrupted registry")
    failed = subprocess.run(command(root), cwd=str(Path(__file__).parents[2]),
        capture_output=True, text=True, encoding="utf-8", timeout=30,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    assert failed.returncode == 2
    assert "127.0.0.1:" not in failed.stdout + failed.stderr
