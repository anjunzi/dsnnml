"""Publish actual owned export once; no overwrite, retraining or external release."""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from dsnnml._paths import plain_path
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import OrderConflictError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication import publish_seeded_delivery
from dsnnml.service.tpe_seed_publication_inspection import load_published_seeded_delivery
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import EXPORT_SETTLEMENT_FIELD, PUBLICATION_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU export source")
@pytest.mark.parametrize("mode", ["success", "existing", "partial"])
def test_local_publication_is_single_use_and_no_overwrite(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserve_seeded_delivery(repository, tmp_path, "child")
    execute_owned_seeded_export(repository, tmp_path, "child")
    root = tmp_path / "child"
    before = _files(root / "seeded-tpe-delivery"), _files(root / "tpe"), _files(tmp_path / "run")
    record = repository.get_run("child")
    bill = record[EXPORT_SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**record, EXPORT_SETTLEMENT_FIELD: {**bill, "phase": "commit_uncertain"}})
    with pytest.raises(ValueError, match="committed settled export"):
        publish_seeded_delivery(repository, tmp_path, "child")
    assert PUBLICATION_FIELD not in repository.get_run("child")
    with repository._connect() as connection:
        repository._upsert_run(connection, record)
    model = root / "onnx/blackbox_step.onnx"
    if mode == "existing":
        model.parent.mkdir()
        model.write_bytes(b"existing user model")
    if mode == "partial":
        link = os.link
        def interrupted_link(source, target, *args, **kwargs):
            if plain_path(target) == root / "cnn/cnn_field.pt":
                raise OSError("injected partial publication")
            return link(source, target, *args, **kwargs)
        monkeypatch.setattr(os, "link", interrupted_link)
    if mode == "success":
        result = publish_seeded_delivery(repository, tmp_path, "child")
        saved = repository.get_run("child")[PUBLICATION_FIELD]
        assert saved["phase"] == "published"
        assert json.loads((root / "seeded-tpe-publication.json").read_text()) == saved
        for item in saved["artifacts"].values():
            assert hashlib.sha256((root / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        assert Path(result.artifacts["model"]) == model
        assert saved["artifacts"]["model"]["sha256"] == bill["artifacts"]["model"]["sha256"]
        reader = ReadOnlyRunRepository(repository.db_path)
        published_files, rng = _files(root), torch.get_rng_state().clone()
        run_record = repository.get_run_with_order("child")
        loaded = load_published_seeded_delivery(reader, tmp_path, "child")
        assert loaded.artifacts == result.artifacts and loaded.outputs == result.outputs
        assert _files(root) == published_files and torch.equal(torch.get_rng_state(), rng)
        assert repository.get_run_with_order("child") == run_record
        token = CancellationToken()
        token.request("cancel publication inspection")
        with pytest.raises(CancellationRequested):
            load_published_seeded_delivery(reader, tmp_path, "child", cancellation_token=token)
        model.write_bytes(model.read_bytes() + b"tampered published model")
        changed_files = _files(root)
        with pytest.raises(ValueError, match="published artifact"):
            load_published_seeded_delivery(reader, tmp_path, "child")
        assert _files(root) == changed_files and repository.get_run_with_order("child") == run_record
    else:
        with pytest.raises(ValueError if mode == "existing" else OSError,
                           match="overwrite" if mode == "existing" else "partial publication"):
            publish_seeded_delivery(repository, tmp_path, "child")
        saved = repository.get_run("child")[PUBLICATION_FIELD]
        assert saved["phase"] == "failed" and saved["artifacts_may_exist"] == (mode == "partial")
        assert not (root / "seeded-tpe-publication.json").exists()
        if mode == "existing":
            assert model.read_bytes() == b"existing user model"
        else:
            assert model.is_file() and not (root / "cnn/cnn_field.pt").exists()
        with pytest.raises(ValueError, match="matching commit state"):
            load_published_seeded_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, "child")
    assert saved["charged_seconds"] == bill["charged_seconds"] + saved["publication_elapsed_seconds"]
    assert saved["reserved_epochs"] == 9 and not saved["run_success_authorized"]
    assert repository.get_run("child")["status"] == "running"
    with pytest.raises(OrderConflictError):
        publish_seeded_delivery(repository, tmp_path, "child")
    assert (_files(root / "seeded-tpe-delivery"), _files(root / "tpe"), _files(tmp_path / "run")) == before


@pytest.mark.parametrize("length", [240, 280])
@pytest.mark.parametrize("mode", ["success", "existing", "partial", "verify_failed"])
def test_long_publication_preserves_bytes_and_no_overwrite(tmp_path, monkeypatch, length, mode):
    """Real staging/link I/O; synthetic bytes do not certify a numerical model."""
    from types import SimpleNamespace

    from dsnnml._paths import io_path, plain_path
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_publication import _targets
    from dsnnml.service.tpe_seed_publication import _stage_publish

    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    source = root / "seeded-tpe-delivery/trial-001"
    io_path(source).mkdir(parents=True)
    payloads = {"model": b"synthetic onnx", "checkpoint": b"synthetic weights",
                "report": b"{}", "base_card": b'{"artifacts":{}}'}
    bill = {"artifacts": {}}
    for key, payload in payloads.items():
        path = source / key
        io_path(path).write_bytes(payload)
        bill["artifacts"][key] = dict(path=path.relative_to(root).as_posix(),
                                      sha256=hashlib.sha256(payload).hexdigest())
    targets = _targets(root)
    receipt = root / "seeded-tpe-publication.json"
    if mode == "existing":
        io_path(targets["model"].parent).mkdir()
        io_path(targets["model"]).write_bytes(b"existing user model")
    calls = []
    link = os.link

    def interrupted_link(source, target, *args, **kwargs):
        if mode == "partial" and plain_path(target) == targets["checkpoint"]:
            raise OSError("injected partial publication")
        return link(source, target, *args, **kwargs)

    def verify():
        calls.append("verify")
        if mode == "verify_failed":
            raise ValueError("injected final proof failure")

    monkeypatch.setattr(os, "link", interrupted_link)
    context = SimpleNamespace(cancellation_token=_Deadline(30, None))

    def publish():
        return _stage_publish(root, bill, context, verify, lambda: calls.append("attempt"), receipt)

    if mode == "success":
        card, artifacts = publish()
        assert calls == ["verify"] + ["attempt"] * 5
        assert card["artifacts"]["onnx_step_model"] == str(targets["model"])
        for name, item in artifacts.items():
            path = root / item["path"]
            assert plain_path(path) == path
            assert hashlib.sha256(io_path(path).read_bytes()).hexdigest() == item["sha256"]
            if name in {"model", "checkpoint", "report"}:
                assert io_path(path).read_bytes() == payloads[name]
        before = _files(root)
        with pytest.raises(ValueError, match="overwrite"):
            publish()
        assert _files(root) == before
    elif mode == "existing":
        with pytest.raises(ValueError, match="overwrite"):
            publish()
        assert calls == []
        assert io_path(targets["model"]).read_bytes() == b"existing user model"
    elif mode == "partial":
        with pytest.raises(OSError, match="injected partial publication"):
            publish()
        assert calls == ["verify", "attempt", "attempt"]
        assert io_path(targets["model"]).read_bytes() == payloads["model"]
        assert not io_path(targets["checkpoint"]).exists()
    else:
        with pytest.raises(ValueError, match="injected final proof failure"):
            publish()
        assert calls == ["verify"]
        assert not any(io_path(path).exists() for path in targets.values())
    assert not io_path(receipt).exists()  # Only caller may settle or authorize success.
    assert not list(io_path(root).glob(".cnn-delivery-*"))
    for key, payload in payloads.items():
        assert io_path(source / key).read_bytes() == payload


@pytest.mark.parametrize('length', [160, 240, 280])
@pytest.mark.parametrize('mode', ['success', 'bytes', 'path', 'during'])
def test_long_published_files_can_be_rechecked(tmp_path, monkeypatch, length, mode):
    """Real file/SQL boundary; synthetic proofs do not certify numerical completion."""
    import hashlib
    from types import SimpleNamespace

    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_publication_inspection as inspection
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_seed_publication import _stage_publish
    from tests.service.test_cnn_progress_inspection import _files

    root = tmp_path / ('x' * max(1, length - len(str(tmp_path)) - 1))
    source = root / 'seeded-tpe-delivery/trial-001'
    io_path(source).mkdir(parents=True)
    payloads = {'model': b'synthetic onnx', 'checkpoint': b'synthetic weights',
                'report': b'{}', 'base_card': b'{"artifacts":{}}'}
    bill = {'artifacts': {}}
    for name, payload in payloads.items():
        path = source / name
        io_path(path).write_bytes(payload)
        bill['artifacts'][name] = dict(path=path.relative_to(root).as_posix(),
                                      sha256=hashlib.sha256(payload).hexdigest())
    context = SimpleNamespace(cancellation_token=_Deadline(30, None))
    card, artifacts = _stage_publish(root, bill, context, lambda: None, lambda: None,
                                     root / 'seeded-tpe-publication.json')
    sentinel = object()
    monkeypatch.setattr(inspection, '_node_result', lambda *args: sentinel)
    target = root / artifacts['model']['path']
    if mode == 'bytes':
        io_path(target).write_bytes(b'tampered')
    if mode == 'path':
        artifacts['model']['path'] = 'other/model.onnx'
    calls = []
    snapshots = [_files(root)]

    def verify_source():
        calls.append(True)
        if mode == 'during':
            io_path(target).write_bytes(b'changed during final source proof')
            snapshots.append(_files(root))

    def inspect():
        return inspection._inspect_published_files(root, bill, {'artifacts': artifacts}, context, verify_source)

    if mode == 'success':
        assert inspect() is sentinel
        assert calls == [True]
    else:
        with pytest.raises(ValueError, match='published artifact'):
            inspect()
        assert calls == ([True] if mode == 'during' else [])
    assert _files(root) == snapshots[-1]
