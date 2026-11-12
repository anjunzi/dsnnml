"""Two one-epoch CPU candidates, one selected export with no parent fit."""

import json

import onnx
import pytest
import torch

from dsnnml.service.cnn_parallel_delivery import deliver_parallel_candidate
from dsnnml.service.cnn_parallel_execution import evaluate_cnn_candidates
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def test_selects_validation_winner_exports_once_without_retraining(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    journal, records = evaluate_cnn_candidates(context, tmp_path / "run/hpo" / ("a" * 32))
    def forbidden_step(*args, **kwargs):
        raise AssertionError("selected candidate must not train again")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden_step)
    exports = []
    original = torch.onnx.export
    def export(*args, **kwargs):
        exports.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(torch.onnx, "export", export)
    result = deliver_parallel_candidate(context, journal)
    report = result.outputs["summary"]["hpo"]
    assert report["selected_trial"] == min(records, key=lambda row: row["best_val_loss"])["trial"]
    assert report["test_used_for_selection"] is False and exports == [True]
    assert result.outputs["summary"]["resumed_from_epoch"] == 1
    onnx.checker.check_model(onnx.load(result.artifacts["model"]))
    card = json.loads((tmp_path / "run/card.json").read_text(encoding="utf-8"))
    assert card["training"]["hpo"] == report
    assert len(list(journal.attempt.glob("trial-*/onnx/*.onnx"))) == 1
    assert journal.state["phase"] == "delivered"
    with pytest.raises(ValueError, match="transition"):
        deliver_parallel_candidate(context, journal)


def test_failed_publication_retries_completed_candidates_without_new_epochs(tmp_path, monkeypatch):
    from dsnnml.service import cnn_parallel_delivery

    data = _data(tmp_path / "data.npz")
    parameters = {"epochs": 1, "hpo": spec()}
    source = _context(tmp_path / "source", data, parameters=parameters)
    target = _context(tmp_path / "target", data, source="source", parameters=parameters)
    journal, _ = evaluate_cnn_candidates(source, tmp_path / "source/hpo" / ("a" * 32))
    evaluated_time = journal.state["elapsed_seconds"]
    original = cnn_parallel_delivery._publish
    def fail(*args, **kwargs):
        raise OSError("injected final publication failure")
    monkeypatch.setattr(cnn_parallel_delivery, "_publish", fail)
    with pytest.raises(OSError, match="publication failure"):
        deliver_parallel_candidate(source, journal)
    assert journal.state["phase"] == "failed"
    assert journal.state["elapsed_seconds"] > evaluated_time
    assert not (tmp_path / "source/onnx/blackbox_step.onnx").exists()
    source_bytes = journal.path.read_bytes()
    monkeypatch.setattr(cnn_parallel_delivery, "_publish", original)
    recovered, _ = evaluate_cnn_candidates(target, tmp_path / "target/hpo" / ("b" * 32), source_context=source)
    assert [a["action"] for a in recovered.state["inherited_budget"]["actions"]] == ["reuse", "reuse"]
    assert recovered.state["reserved_epochs"] == 2
    for number in (1, 2):
        events = [json.loads(line) for line in (recovered.attempt / f"trial-{number:03d}/events.jsonl").read_text().splitlines()]
        assert not any(row["event"] == "epoch" for row in events)
    result = deliver_parallel_candidate(target, recovered)
    onnx.checker.check_model(onnx.load(result.artifacts["model"]))
    assert recovered.state["phase"] == "delivered" and journal.path.read_bytes() == source_bytes
