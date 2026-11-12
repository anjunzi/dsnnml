"""Long-path delivery IO keeps old artifacts and plain diagnostic identities."""

import json
from types import SimpleNamespace

import pytest

from dsnnml._paths import io_path, plain_path
from dsnnml.service import cnn_execution as module


@pytest.mark.parametrize("prefixed", [False, True])
def test_long_checkpoint_pruning_preserves_active_and_unrelated_files(tmp_path, prefixed):
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    root = tmp_path / ("c" * 100) / ("d" * 100)
    store = RunCheckpointStore(io_path(root) if prefixed else root,
                               component="CNNFieldEncoder", node_id="cnn",
                               execution_fingerprint="c" * 64)
    sentinel = io_path(root / "unrelated.pt")
    sentinel.write_bytes(b"not owned")
    first = store.save({"value": 1}, completed_epoch=1)
    second = store.save({"value": 2}, completed_epoch=2)
    assert not io_path(first).exists()
    assert io_path(second).is_file()
    payload, status = store.load(store.root)
    assert status == "restored" and payload["value"] == 2
    assert sentinel.read_bytes() == b"not owned"
    store.clear()
    assert not io_path(second).exists()
    assert sentinel.read_bytes() == b"not owned"


def test_long_workspace_delivers_real_cpu_onnx_with_plain_artifact_paths(tmp_path):
    from tests.service.test_cnn_execution import _context

    # Keep the shared SQLite parent short; only the Run/staging path is long.
    workspace = tmp_path / ("w" * (134 - len(str(tmp_path)))) / ("r" * 99)
    context = _context(workspace, parameters={"epochs": 1})
    result = module.execute_cnn_field(context)
    assert len(str(workspace / ".cnn-delivery-12345678" / "model.onnx")) > 260
    for path in result.artifacts.values():
        assert not path.startswith("\\\\?\\")
        assert io_path(path).is_file()
    card = json.loads(io_path(result.artifacts["base_card"]).read_bytes())
    assert card["evaluation"]["onnx_parity"]["passed"] is True
    assert card["training"]["epochs"] == 1
    assert not list(io_path(workspace).glob(".cnn-delivery-*"))


@pytest.mark.parametrize("failure", [None, "publish", "rollback"])
def test_long_staging_publication_and_rollback(tmp_path, monkeypatch, failure):
    workspace = tmp_path / ("w" * (234 - len(str(tmp_path))))
    io_path(workspace).mkdir()
    old = workspace / "card.json"
    io_path(old).write_bytes(b"original")
    output = workspace / "onnx" / "model.onnx"
    original_replace = module.os.replace

    def replace(source, destination):
        if failure and plain_path(source).name == "model.onnx":
            raise OSError("injected publication failure")
        if failure == "rollback" and plain_path(source).name.startswith("backup-"):
            raise OSError("injected rollback failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", replace)

    def publish():
        with module._staging_directory(workspace) as stage:
            io_path(stage / "card.json").write_bytes(b"replacement")
            io_path(stage / "model.onnx").write_bytes(b"model")
            module._publish([(stage / "card.json", old), (stage / "model.onnx", output)],
                            SimpleNamespace(cancellation_token=None))

    if failure:
        with pytest.raises(RuntimeError if failure == "rollback" else OSError,
                           match="CNN rollback incomplete" if failure == "rollback" else "^injected publication failure$"):
            publish()
    else:
        publish()
    if failure == "rollback":
        recovery = next(io_path(workspace).glob(".cnn-delivery-*/recovery.json"))
        record = json.loads(recovery.read_bytes())["unrestored_files"][0]
        assert record["destination"] == str(old)
        assert not record["backup"].startswith("\\\\?\\")
        assert io_path(record["backup"]).read_bytes() == b"original"
    else:
        assert io_path(old).read_bytes() == (b"original" if failure else b"replacement")
        assert not list(io_path(workspace).glob(".cnn-delivery-*"))
    assert io_path(output).exists() is (failure is None)
