"""Actual seed evidence, aggregate selection and predeclared delivery seed."""

import hashlib

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from dsnnml.service.tpe_seed_selection import inspect_seeded_selection
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_cnn_resume import _data
from tests.service.test_tpe_seed_order import order_fixture
from tests.service.test_tpe_seed_retry_execution import continuous


@pytest.mark.parametrize("aggregation,seed", [("mean", 7), ("worst", 3)])
def test_actual_aggregate_selection_is_readonly_and_fixed_seed(tmp_path, monkeypatch, aggregation, seed):
    order = order_fixture(tmp_path)
    data = _data(tmp_path / "data.npz")
    order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    policy = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["repetitions"]
    policy.update(aggregation=aggregation, delivery_seed=seed)
    root, snapshot = continuous(tmp_path, order)
    compiled = prepare_seeded_tpe_order(order, root, "continuous")
    before, rng = _files(root), torch.get_rng_state().clone()
    _forbid_writes(monkeypatch)
    result = inspect_seeded_selection(compiled, expected_journal_sha256=snapshot["sha256"], timeout_seconds=30)
    expected = min((event for event in snapshot["state"]["history"] if event["kind"] == "completed"),
                   key=lambda event: (event["value"], event["number"]))
    assert result["selected_candidate_number"] == expected["number"]
    assert result["selection_value"] == expected["value"]
    assert result["selected_receipt"]["record"]["parameters"]["seed"] == seed == result["delivery_seed"]
    assert len(result["candidates"]) == 2
    assert all(item["aggregate_value"] == item[aggregation] for item in result["candidates"])
    assert not result["delivery_authorized"] and not result["training_performed"] and not result["test_used_for_selection"]
    with pytest.raises(ValueError, match="owner journal pin"):
        inspect_seeded_selection(compiled, expected_journal_sha256="0" * 64, timeout_seconds=30)
    token = CancellationToken()
    token.request("cancel selection")
    compiled["context"].cancellation_token = token
    with pytest.raises(CancellationRequested):
        inspect_seeded_selection(compiled, expected_journal_sha256=snapshot["sha256"], timeout_seconds=30)
    assert _files(root) == before and torch.equal(torch.get_rng_state(), rng)
    compiled["context"].cancellation_token = None
    checkpoint = next(root.rglob("*resume.json"))
    checkpoint.write_bytes(checkpoint.read_bytes() + b"\n")
    tampered = _files(root)
    with pytest.raises(ValueError):
        inspect_seeded_selection(compiled, expected_journal_sha256=snapshot["sha256"], timeout_seconds=30)
    assert _files(root) == tampered  # No implicit repair or training fallback.


def test_pending_search_cannot_select_or_create_seed_artifacts(tmp_path, monkeypatch):
    order = order_fixture(tmp_path)
    root = tmp_path / "run"
    (root / "tpe").mkdir()
    compiled = prepare_seeded_tpe_order(order, root, "run")
    search = open_seeded_search(compiled)
    search.initialize()
    search.advance(0, lambda journal, seed: seeded_candidate_context(compiled, journal, seed))
    snapshot, before = search.read(), _files(root)
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError, match="complete search"):
        inspect_seeded_selection(compiled, expected_journal_sha256=snapshot["sha256"], timeout_seconds=30)
    assert _files(root) == before


@pytest.mark.parametrize("limit", [True, 0, float("nan"), float("inf")])
def test_selection_rejects_invalid_time_before_inspection(limit):
    with pytest.raises(ValueError, match="timeout"):
        inspect_seeded_selection({}, expected_journal_sha256="0" * 64, timeout_seconds=limit)
