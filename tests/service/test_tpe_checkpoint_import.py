"""Minimal CPU checkpoint transfer, not dispatch or cumulative retry acceptance."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.cnn_execution import _parameters
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint, cnn_progress
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_cnn_resume import _context, _interrupted
from tests.service.test_tpe_cnn_completion import prepared


def _source_target(tmp_path, partial):
    root = tmp_path / "source"
    root.mkdir()
    journal, source = prepared(root, train=not partial, reserve=not partial)
    event = journal.read()["state"]["history"][-1]
    if partial:
        source.payload["parameters"]["epochs"] = 3
        source.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(source))
        journal.reserve_cnn(1, source)
        _interrupted(source)
        source.cancellation_token = None
    evidence = cnn_progress(journal.identity, event, source, root)
    target = _context(tmp_path / "target" / "trial-001", root / "data.npz",
                      parameters=source.parameters, fingerprint=source.execution_fingerprint)
    return journal, event, source, target, evidence


@pytest.mark.parametrize("partial", [False, True])
def test_transfer_preserves_source_and_verifies_target_without_training(tmp_path, monkeypatch, partial):
    journal, event, source, target, evidence = _source_target(tmp_path, partial)
    before = _files(tmp_path / "source")
    _forbid_writes(monkeypatch)
    result = import_tpe_checkpoint(journal.identity, event, source, target, expected=evidence["checkpoint"])
    assert result["import_verified"] is True
    assert result["recovery_authorized"] is False
    assert result["progress"] == evidence["progress"]
    assert _files(tmp_path / "source") == before
    assert not list((tmp_path / "target").rglob("*.onnx"))
    with pytest.raises(ValueError, match="empty"):
        import_tpe_checkpoint(journal.identity, event, source, target, expected=evidence["checkpoint"])


@pytest.mark.parametrize("fault", ["pin", "parameters", "same", "cancel"])
def test_transfer_rejects_before_target_copy(tmp_path, monkeypatch, fault):
    journal, event, source, target, evidence = _source_target(tmp_path, False)
    pointer = evidence["checkpoint"]
    if fault == "pin":
        pointer = dict(pointer, sha256="0" * 64)
    elif fault == "parameters":
        target.payload["parameters"]["epochs"] = 4
    elif fault == "cancel":
        target.cancellation_token = CancellationToken()
        target.cancellation_token.request("cancel import")
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    with pytest.raises((ValueError, CancellationRequested)):
        import_tpe_checkpoint(journal.identity, event, source, source if fault == "same" else target,
                              expected=pointer)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("fault", ["corrupt_target", "copy_failure"])
def test_failed_copy_never_authorizes_or_silently_reuses_target(tmp_path, monkeypatch, fault):
    import dsnnml.service.tpe_checkpoint_import as module

    journal, event, source, target, evidence = _source_target(tmp_path, True)
    before = _files(tmp_path / "source")
    original = module.import_candidate

    def damaged_copy(*args, **kwargs):
        original(*args, **kwargs)
        if fault == "copy_failure":
            raise OSError("injected failure after checkpoint copy")
        next(target.runtime.local_workspace().rglob("*.pt")).write_bytes(b"corrupt")

    monkeypatch.setattr(module, "import_candidate", damaged_copy)
    _forbid_writes(monkeypatch)
    with pytest.raises((ValueError, OSError)):
        module.import_tpe_checkpoint(journal.identity, event, source, target, expected=evidence["checkpoint"])
    assert _files(tmp_path / "source") == before
    assert list(target.runtime.local_workspace().iterdir())
    with pytest.raises(ValueError, match="empty"):
        module.import_tpe_checkpoint(journal.identity, event, source, target, expected=evidence["checkpoint"])


@pytest.mark.parametrize("occupied", [False, True])
@pytest.mark.parametrize("length", [230, 280])
def test_checkpoint_import_long_target_still_requires_empty_directory(tmp_path, monkeypatch, occupied, length):
    """Real target admission; doubles stop before numerical inspection/copy."""
    from types import SimpleNamespace

    from dsnnml._paths import io_path
    from dsnnml.service import tpe_checkpoint_import as module
    from dsnnml.service.node_runner import NodeRuntimeResources

    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    source_path, target_path = root / "source/trial-001", root / "child/trial-001"
    io_path(source_path).mkdir(parents=True)
    io_path(target_path).mkdir(parents=True)
    if occupied:
        io_path(target_path / "partial.pt").write_bytes(b"retained partial checkpoint")
    source = SimpleNamespace(runtime=NodeRuntimeResources.from_local_workspace("source", source_path),
                             envelope={}, cancellation_token=None)
    target = SimpleNamespace(runtime=NodeRuntimeResources.from_local_workspace("child", target_path),
                             envelope={}, cancellation_token=None)
    monkeypatch.setattr(module, "cnn_candidate", lambda *args: {"parameters": {}})

    def reached_proof(*args, **kwargs):
        raise RuntimeError("numerical proof reached; no permission granted")

    monkeypatch.setattr(module, "cnn_progress", reached_proof)
    before = _files(root)
    error, message = (ValueError, "empty owned") if occupied else (RuntimeError, "numerical proof reached")
    with pytest.raises(error, match=message):
        module.import_tpe_checkpoint("a" * 64, {"number": 0}, source, target, expected={})
    assert _files(root) == before
