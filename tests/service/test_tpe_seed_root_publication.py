"""Root publication uses real CPU evidence and never overwrites or retrains."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from dsnnml._paths import plain_path
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_settlement import ROOT_EXPORT_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_export_supervision import execute_owned_root_export
from dsnnml.service.tpe_seed_root_publication import (
    ROOT_PUBLICATION_FIELD,
    publish_seeded_root_delivery,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root export")
@pytest.mark.parametrize("mode", ["success", "existing", "partial", "tamper"])
def test_root_publication_is_single_use(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    execute_owned_root_export(repository, tmp_path, "run")
    root = tmp_path / "run"
    record = repository.get_run("run")
    bill = record[ROOT_EXPORT_SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**record, ROOT_EXPORT_SETTLEMENT_FIELD: {**bill, "phase": "commit_uncertain"}})
    with pytest.raises(ValueError, match="committed settled export"):
        publish_seeded_root_delivery(repository, tmp_path, "run")
    assert ROOT_PUBLICATION_FIELD not in repository.get_run("run")
    with repository._connect() as connection:
        repository._upsert_run(connection, record)
    model = root / "onnx/blackbox_step.onnx"
    if mode == "existing":
        model.parent.mkdir()
        model.write_bytes(b"user model")
    elif mode == "partial":
        link = os.link

        def interrupted_link(source, target, *args, **kwargs):
            if plain_path(target) == root / "cnn/cnn_field.pt":
                raise OSError("partial publication")
            return link(source, target, *args, **kwargs)
        monkeypatch.setattr(os, "link", interrupted_link)
    elif mode == "tamper":
        source = root / bill["artifacts"]["model"]["path"]
        source.write_bytes(source.read_bytes() + b"tampered")
    before = _files(root / "tpe"), _files(root / "seeded-tpe-delivery")
    if mode == "success":
        result = publish_seeded_root_delivery(repository, tmp_path, "run")
        saved = repository.get_run("run")[ROOT_PUBLICATION_FIELD]
        assert saved["phase"] == "published" and len(saved["artifacts"]) == 5
        assert json.loads((root / "seeded-tpe-root-publication.json").read_text()) == saved
        assert Path(result.artifacts["model"]) == model
        for item in saved["artifacts"].values():
            assert hashlib.sha256((root / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        assert saved["artifacts"]["model"]["sha256"] == bill["artifacts"]["model"]["sha256"]
    else:
        with pytest.raises(OSError if mode == "partial" else ValueError):
            publish_seeded_root_delivery(repository, tmp_path, "run")
        saved = repository.get_run("run")[ROOT_PUBLICATION_FIELD]
        assert saved["phase"] == "failed" and saved["artifacts_may_exist"] == (mode == "partial")
        assert not (root / "seeded-tpe-root-publication.json").exists()
        if mode == "existing":
            assert model.read_bytes() == b"user model"
        elif mode == "partial":
            assert model.is_file() and not (root / "cnn/cnn_field.pt").exists()
        else:
            assert not model.exists()
    assert saved["charged_seconds"] == bill["charged_seconds"] + saved["publication_elapsed_seconds"]
    assert saved["reserved_epochs"] == 8 and not saved["run_success_authorized"]
    assert repository.get_run("run")["status"] == "running"
    files, current = _files(root), repository.get_run("run")
    with pytest.raises(OrderConflictError):
        publish_seeded_root_delivery(repository, tmp_path, "run")
    assert _files(root) == files and repository.get_run("run") == current
    assert (_files(root / "tpe"), _files(root / "seeded-tpe-delivery")) == before
