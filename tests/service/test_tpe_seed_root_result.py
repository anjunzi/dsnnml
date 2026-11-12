"""Real root selection proof through a read-only repository; no fitting/repair."""

import json
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_execution import (
    execute_owned_seeded_root,
    inspect_seeded_root_result,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root selection")
def test_root_result_reverifies_numerics_without_writes(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    root = tmp_path / "run"
    before, record = _files(root), repository.get_run_with_order("run")
    reader = ReadOnlyRunRepository(repository.db_path)
    _forbid_writes(monkeypatch)
    rng = torch.get_rng_state().clone()
    result = inspect_seeded_root_result(reader, tmp_path, "run")
    selected = result["selection"]
    assert selected["delivery_seed"] == 7 and len(selected["candidates"]) == 2
    expected = min(selected["candidates"], key=lambda item: (item["aggregate_value"], item["number"]))
    assert selected["selected_candidate_number"] == expected["number"]
    assert selected["selection_value"] == expected["aggregate_value"]
    assert not selected["training_performed"] and not selected["test_used_for_selection"]
    assert not result["delivery_authorized"] and not result["settlement_performed"] and not result["run_success_authorized"]
    assert result["terminal"]["reserved_epochs"] == 8
    assert result["verification_elapsed_seconds"] > 0
    assert _files(root) == before and repository.get_run_with_order("run") == record
    assert torch.equal(torch.get_rng_state(), rng)
    canceled = CancellationToken()
    canceled.request("cancel root inspection")
    with pytest.raises(CancellationRequested):
        inspect_seeded_root_result(reader, tmp_path, "run", cancellation_token=canceled)
    terminal = root / "tpe/root-terminal.json"
    original = terminal.read_bytes()
    value = json.loads(original)
    for change in ({"reserved_epochs": 7}, {"elapsed_seconds": True}, {"phase": "failed"}, {"extra": 1}):
        terminal.write_text(json.dumps({**value, **change}))
        changed = _files(root)
        with pytest.raises(ValueError, match="terminal differs"):
            inspect_seeded_root_result(reader, tmp_path, "run")
        assert _files(root) == changed
    terminal.write_bytes(original)  # Restore only this test's controlled corruption.
    checkpoint = next(root.glob("tpe/candidate-*/seed-*/trial-*/checkpoints/in_progress/*.pt"))
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tampered")
    changed = _files(root)
    with pytest.raises(ValueError):
        inspect_seeded_root_result(reader, tmp_path, "run")
    assert _files(root) == changed and repository.get_run_with_order("run") == record
