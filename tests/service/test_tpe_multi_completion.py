import json

import pytest

from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_journal import TPEProposalJournal
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_tpe_cnn_completion import forbid_training
from tests.training.test_tpe_multi_objective_replay import specification


def prepared(tmp_path, reverse=False):
    pytest.importorskip("optuna")
    spec = specification()
    spec.update(space={"lr": [0.003]}, max_trials=1)
    if reverse:
        spec["multi_objective"]["objectives"].reverse()
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    journal.initialize(spec, max_reserved_epochs=1)
    event = journal.propose(0)["event"]
    context = _context(tmp_path / "trial-001", _data(tmp_path / "data.npz"),
                       parameters={"epochs": 1, "channels": [2], **event["params"]})
    context.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(context))
    journal.reserve_cnn(1, context)
    execute_cnn_field(context, _selection_only=True)
    return journal, context


@pytest.mark.parametrize("reverse", [False, True])
def test_real_completion_vector_from_checkpoint_no_retraining(tmp_path, monkeypatch, reverse):
    journal, context = prepared(tmp_path, reverse)
    forbid_training(monkeypatch)
    result = journal.complete_cnn(2, context)
    state = TPEProposalJournal(journal.directory, journal.identity).read()["state"]
    record = state["receipts"][0]["record"]
    expected = [record["best_val_loss"], record["trainable_parameter_count"]]
    if reverse:
        expected.reverse()
    assert result["event"]["value"] == expected
    assert state["epoch_budget"]["reserved"] == 1
    assert journal.propose(3)["status"] == "complete"
    assert not list(tmp_path.rglob("*.onnx"))


@pytest.mark.parametrize("change", ["vector", "record_count", "priority"])
def test_changed_vector_or_evidence_fails_closed(tmp_path, monkeypatch, change):
    journal, context = prepared(tmp_path)
    forbid_training(monkeypatch)
    journal.complete_cnn(2, context)
    path = journal.directory / "0003.json"
    state = json.loads(path.read_text())
    if change == "vector":
        state["history"][-1]["value"][0] += 1
    elif change == "record_count":
        state["receipts"][0]["record"]["trainable_parameter_count"] += 1
        state["history"][-1]["value"][1] += 1
    else:
        state["spec"]["multi_objective"]["selection"]["priority"].reverse()
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError):
        journal.read()


def test_scalar_selection_cannot_silently_deliver_a_vector_search():
    from dsnnml.service.tpe_selection import inspect_tpe_selection

    with pytest.raises(ValueError, match="dedicated numerical selection"):
        inspect_tpe_selection(None, specification(), expected_journal_sha256="a" * 64)
