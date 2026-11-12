"""Immutable local registration, restart, and publication failure; no training."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from dsnnml.inference import EngineError, InferenceEngine
from tests.inference.test_model_identity import model


def test_real_process_restart_uses_registered_bytes_not_source(tmp_path):
    root = tmp_path / "registry"
    source = model(tmp_path / "source.onnx", 7)
    engine = InferenceEngine(registry_dir=root)
    info = engine.register_model("版本/one", str(source))
    session = engine.create_session(info.model_id)
    assert engine.register_model(info.model_id, str(source)) == info
    model(source, 99)  # Source no longer contains the registered model.
    code = """
import json, sys
import onnx
from dsnnml.inference import InferenceEngine, EngineError
engine = InferenceEngine(registry_dir=sys.argv[1])
info = engine.list_models()[0]
try:
    engine.session_info(sys.argv[2])
except EngineError:
    missing = True
else:
    missing = False
print(json.dumps({'sha': info.model_sha256, 'id': info.model_id,
    'prediction': engine.predict(info.model_id, [[0]])[0].tolist(), 'session_missing': missing}))
"""
    run = subprocess.run([sys.executable, "-c", code, str(root), session.session_id],
                         capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    evidence = json.loads(run.stdout)
    assert evidence == {"sha": info.model_sha256, "id": info.model_id,
                        "prediction": [[7.0]], "session_missing": True}
    with pytest.raises(EngineError):
        InferenceEngine(registry_dir=root).register_model(info.model_id, str(source))


@pytest.mark.parametrize("damage", ["bytes", "missing", "id", "version", "size", "digest"])
def test_corrupt_registration_fails_closed(tmp_path, damage):
    root = tmp_path / "registry"
    engine = InferenceEngine(registry_dir=root)
    engine.register_model("one", str(model(tmp_path / "source.onnx", 1)))
    directory = root / hashlib.sha256(b"one").hexdigest()
    if damage == "bytes":
        (directory / "model.onnx").write_bytes(b"broken")
    elif damage == "missing":
        (directory / "model.onnx").unlink()
    else:
        record = json.loads((directory / "record.json").read_text(encoding="utf-8"))
        key, value = {"id": ("model_id", "other"), "version": ("schema_version", True),
                      "size": ("size_bytes", True), "digest": ("model_sha256", "wrong")}[damage]
        record[key] = value
        (directory / "record.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(EngineError, match="拒绝启动"):
        InferenceEngine(registry_dir=root)
    # Existing engine still executes its immutable in-memory snapshot.
    np.testing.assert_array_equal(engine.predict("one", [[0]])[0], [[1]])


def test_failure_before_publish_and_pending_ignored(tmp_path, monkeypatch):
    from dsnnml.inference import registry

    root = tmp_path / "registry"
    engine = InferenceEngine(registry_dir=root)
    source = model(tmp_path / "source.onnx", 1)
    def failure(*args):
        raise OSError("injected rename failure")
    monkeypatch.setattr(registry.os, "rename", failure)
    with pytest.raises(EngineError, match="未发布"):
        engine.register_model("one", str(source))
    assert engine.list_models() == []
    assert list(root.iterdir()) == []
    pending = root / ".pending-interrupted"
    pending.mkdir()
    (pending / "model.onnx").write_bytes(b"partial")
    assert InferenceEngine(registry_dir=root).list_models() == []
    assert pending.is_dir()  # No automatic deletion of interruption evidence.


@pytest.mark.parametrize("same", [False, True])
def test_two_publishers_compare_without_overwrite(tmp_path, monkeypatch, same):
    from dsnnml.inference import registry

    root = tmp_path / "registry"
    engines = [InferenceEngine(registry_dir=root), InferenceEngine(registry_dir=root)]
    paths = [model(tmp_path / (str(i) + ".onnx"), 1 if same else i) for i in (1, 2)]
    original = registry.os.rename
    barrier = Barrier(2)
    def racing(source, destination):
        barrier.wait(timeout=10)
        return original(source, destination)
    monkeypatch.setattr(registry.os, "rename", racing)
    def publish(pair):
        engine, path = pair
        try:
            return engine.register_model("one", str(path)).model_sha256
        except EngineError:
            assert engine.list_models() == []
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, zip(engines, paths)))
    assert sum(item is not None for item in results) == (2 if same else 1)
    loaded = InferenceEngine(registry_dir=root).list_models()
    assert len(loaded) == 1 and loaded[0].model_sha256 in results


def test_invalid_model_is_not_persisted_and_unrelated_root_is_refused(tmp_path):
    root = tmp_path / "registry"
    engine = InferenceEngine(registry_dir=root)
    source = tmp_path / "bad.onnx"
    source.write_bytes(b"invalid")
    with pytest.raises(EngineError):
        engine.register_model("bad", str(source))
    assert not root.exists()
    root.mkdir()
    (root / "unrelated.txt").write_text("preserve", encoding="utf-8")
    with pytest.raises(EngineError):
        InferenceEngine(registry_dir=root)
    assert (root / "unrelated.txt").read_text() == "preserve"


def test_cli_loads_registry_before_listener_and_refuses_corruption(tmp_path, monkeypatch):
    from dsnnml.inference import grpc_server
    from scripts import serve_inference

    root = tmp_path / "registry"
    InferenceEngine(registry_dir=root).register_model("one", str(model(tmp_path / "source.onnx", 1)))
    calls = []
    class FakeServer:
        _port = 12345
        def start(self):
            calls.append("start")
        def wait_for_termination(self):
            calls.append("wait")
        def stop(self, grace):
            calls.append("stop")
            return self
        def wait(self, timeout):
            calls.append("closed")
    def create(engine, **kwargs):
        assert kwargs == {"port": 0, "host": "127.0.0.1"}
        np.testing.assert_array_equal(engine.predict("one", [[0]])[0], [[1]])
        return FakeServer()
    monkeypatch.setattr(grpc_server, "create_server", create)
    argv = ["--registry-dir", str(root), "--host", "127.0.0.1", "--port", "0"]
    assert serve_inference.main(argv) == 0
    assert calls == ["start", "wait", "stop", "closed"]
    calls.clear()
    (root / hashlib.sha256(b"one").hexdigest() / "model.onnx").write_bytes(b"corrupt")
    assert serve_inference.main(argv) == 2
    assert calls == []
