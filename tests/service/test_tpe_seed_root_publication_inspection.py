"""Root publication reload is readonly and requires the original numeric proof."""

import copy
import hashlib
import json
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_supervision import execute_owned_root_export
from dsnnml.service.tpe_seed_root_publication import (
    ROOT_PUBLICATION_FIELD,
    publish_seeded_root_delivery,
)
from dsnnml.service.tpe_seed_root_publication_inspection import load_published_seeded_root_delivery
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root evidence")
def test_root_publication_readonly_proof_and_tampering(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    execute_owned_root_export(repository, tmp_path, "run")
    reader = ReadOnlyRunRepository(repository.db_path)
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError, match="committed published"):
        load_published_seeded_root_delivery(reader, tmp_path, "run")
    result = publish_seeded_root_delivery(repository, tmp_path, "run")
    root = tmp_path / "run"
    files, record, rng = _files(root), repository.get_run("run"), torch.get_rng_state().clone()
    loaded = load_published_seeded_root_delivery(reader, tmp_path, "run")
    assert loaded.artifacts == result.artifacts and loaded.outputs == result.outputs
    assert _files(root) == files and repository.get_run("run") == record
    assert torch.equal(rng, torch.get_rng_state()) and record["status"] == "running"
    token = CancellationToken()
    token.request("cancel readonly root publication")
    with pytest.raises(CancellationRequested):
        load_published_seeded_root_delivery(reader, tmp_path, "run", cancellation_token=token)
    receipt = root / "seeded-tpe-root-publication.json"
    raw = receipt.read_bytes()

    def replace_publication(value):
        # Private fixture mutation; never a supported repair operation.
        with repository._connect() as connection:
            repository._upsert_run(connection, {**record, ROOT_PUBLICATION_FIELD: value})
        receipt.write_text(json.dumps(value), encoding="utf-8")

    saved = record[ROOT_PUBLICATION_FIELD]
    for change in ({"phase": "publishing"}, {"remaining_seconds": saved["remaining_seconds"] + 1},
                   {"reserved_epochs": True}, {"run_success_authorized": True}, {"unexpected": 1}):
        replace_publication({**saved, **change})
        snapshot, state = _files(root), repository.get_run("run")
        with pytest.raises(ValueError):
            load_published_seeded_root_delivery(reader, tmp_path, "run")
        assert _files(root) == snapshot and repository.get_run("run") == state
    replace_publication(saved)
    receipt.write_bytes(raw)
    model = root / saved["artifacts"]["model"]["path"]
    model.write_bytes(model.read_bytes() + b"changed published bytes")
    with pytest.raises(ValueError, match="published artifact"):
        load_published_seeded_root_delivery(reader, tmp_path, "run")
    forged = copy.deepcopy(saved)
    forged["artifacts"]["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    replace_publication(forged)
    snapshot, state = _files(root), repository.get_run("run")
    with pytest.raises(ValueError, match="content differs"):
        load_published_seeded_root_delivery(reader, tmp_path, "run")
    assert _files(root) == snapshot and repository.get_run("run") == state
    assert torch.equal(rng, torch.get_rng_state())
