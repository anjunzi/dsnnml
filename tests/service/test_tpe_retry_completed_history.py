"""Real completion binding and preparation receipts; simulated numerical evidence."""

import copy
import hashlib
import json

import pytest

from dsnnml.service import tpe_completion as completion
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_history import history_fixture


def completed_history(tmp_path, monkeypatch):
    repo, order, request, root, _, _ = history_fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    prepared = json.loads((root / "tpe-retry-prepared.json").read_text())
    terminal = {"version": "tpe-retry-terminal-v1", "phase": "trials_completed",
                "source_run_id": run["source_job_id"], "child_run_id": root.name}
    (root / "tpe").mkdir(exist_ok=True)
    (root / "tpe/retry-terminal.json").write_text(json.dumps(terminal))
    run[FIELD] = {**prepared, **terminal}
    run["tpe_supervised_settlement"] = {**terminal, "settlement_performed": True, "recovery_authorized": False,
                                        "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}
    report = {"version": "tpe-publication-settlement-v1", "phase": "published", "settlement_performed": False,
              "run_success_authorized": False, "charged_seconds": 30., "remaining_seconds": 90., "reserved_epochs": 3}
    run["tpe_publication"] = {"phase": "published"}
    run["tpe_publication_settlement"] = {**report, "settlement_performed": True}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    (root / "card.json").write_text("{}")
    monkeypatch.setattr(completion, "inspect_publication_settlement", lambda *a, **k: copy.deepcopy(report))
    monkeypatch.setattr(completion, "load_published_tpe_delivery", lambda *a, **k: NodeExecutionResult(outputs={"summary": {}}))
    completion.complete_tpe_run(repo, tmp_path, root.name)
    return repo, order, request, root


@pytest.mark.parametrize("fault", [None, "entry", "card", "run", "ancestor", "receipt"])
def test_completed_preparation_history_revalidates_binding_and_receipts(tmp_path, monkeypatch, fault):
    repo, order, request, root = completed_history(tmp_path, monkeypatch)
    if fault in {"entry", "card", "run"}:
        (root / "tpe-completion" / (fault + ".json")).write_text("{}")
    elif fault == "ancestor":
        source = repo.get_run(root.name)["source_job_id"]
        repo.upsert_run({**repo.get_run(source), "changed": True})
    elif fault == "receipt":
        (root / "tpe-retry-verification-exit.json").write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    if fault:
        with pytest.raises(ValueError):
            supervision.inspect_retry_preparation_history(repo, request, order)
    else:
        report = supervision.inspect_retry_preparation_history(repo, request, order)
        assert not report["current_model_verified"] and not report["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files
