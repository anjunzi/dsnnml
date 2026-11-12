"""No tensor loading/training: deterministic source routing and bounds."""

import json

import pytest

from dsnnml.service.cnn_search_admission import inspect_hpo_retry


@pytest.fixture
def source(tmp_path):
    attempt = tmp_path / "source/hpo" / ("a" * 32)
    attempt.mkdir(parents=True)
    journal = attempt / "search-state.json"
    state = dict(schema_version="1.2", kind="cnn_search_progress", run_id="source",
                 recovery_ready=True, phase="failed")
    journal.write_text(json.dumps(state))
    order = {"recipe_snapshot": {"nodes": [{"component": "CNNFieldEncoder", "parameters": {"hpo": {}}}]}}
    return tmp_path, attempt, journal, state, order


@pytest.mark.parametrize("phase", ["failed", "canceled", "completed"])
def test_terminal_budget_without_receipt_cannot_authorize_service_recovery(source, phase):
    root, _, journal, state, order = source
    state["phase"] = phase
    journal.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="not a supervisor stop receipt"):
        inspect_hpo_retry(None, root, "source", order)


@pytest.mark.parametrize("fault", ["missing", "ambiguous", "duplicate", "not_ready", "identity", "receipt"])
def test_invalid_journal_cannot_fall_back_to_fresh_search(source, fault):
    root, attempt, journal, state, order = source
    if fault == "missing":
        journal.unlink()
    elif fault == "ambiguous":
        (attempt.parent / ("b" * 32)).mkdir()
    elif fault == "duplicate":
        journal.write_text('{"phase":"failed","phase":"trial_running"}')
    elif fault == "receipt":
        (attempt / "supervised-exit.json").write_text("{}")
    else:
        state["recovery_ready" if fault == "not_ready" else "run_id"] = False
        journal.write_text(json.dumps(state))
    class MissingRepository:
        def get_run_with_order(self, job_id):
            return None
    with pytest.raises((ValueError, OSError)):
        inspect_hpo_retry(MissingRepository(), root, "source", order)


def test_non_hpo_does_not_read_source_directory(tmp_path):
    assert inspect_hpo_retry(None, tmp_path / "missing", "source", {}) is None
