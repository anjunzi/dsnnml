"""Completion preparation uses real acceptance and repository, simulated delivery."""

import copy
import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_completion as completion
from dsnnml.service.node_runner import NodeExecutionResult
from tests.service.test_tpe_delivery_preparation_supervision import setup


def published(tmp_path, monkeypatch):
    repo, order, request, root = setup(tmp_path, "verification")
    report = {"version": "tpe-publication-settlement-v1", "phase": "published",
              "settlement_performed": False, "run_success_authorized": False,
              "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 2}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name),
            "tpe_publication": {"phase": "published"},
            "tpe_publication_settlement": {**report, "settlement_performed": True}})
    (root / "card.json").write_text(json.dumps({"evaluation": {"summary": {"r2": .9}}}))
    monkeypatch.setattr(completion, "inspect_publication_settlement", lambda *a, **k: copy.deepcopy(report))
    result = NodeExecutionResult(outputs={"summary": {"r2": .9}})
    monkeypatch.setattr(completion, "load_published_tpe_delivery", lambda *a, **k: copy.deepcopy(result))
    return repo, order, root, report


def test_completion_is_readonly_detached_and_not_success_authorization(tmp_path, monkeypatch):
    repo, order, root, report = published(tmp_path, monkeypatch)
    before = repo.get_run(root.name)
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = completion.inspect_tpe_completion(repo, tmp_path, root.name)
    assert result["version"] == "tpe-completion-evidence-v1"
    assert result["acceptance"]["status"] == "not_requested"
    assert result["final_card"]["acceptance"] == result["acceptance"]
    assert result["summary"]["acceptance"] == result["acceptance"]
    assert result["reserved_epochs"] == 2 and result["charged_seconds"] == 20.
    assert not result["run_success_authorized"]
    assert repo.get_run(root.name) == before
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files
    result["final_card"]["acceptance"]["status"] = "forged"
    assert completion.inspect_tpe_completion(repo, tmp_path, root.name)["acceptance"]["status"] == "not_requested"


@pytest.mark.parametrize("threshold,expected", [(.8, "passed"), (.95, "failed")])
@pytest.mark.parametrize("qualified", [True, False])
def test_completion_acceptance_uses_frozen_criteria_without_changing_delivery(tmp_path, monkeypatch, threshold, expected, qualified):
    from tests.service.test_acceptance import qualified_summary

    repo, order, root, report = published(tmp_path, monkeypatch)
    if qualified:
        (root / "card.json").write_text(json.dumps({"evaluation": qualified_summary(.9)}))
    else:
        expected = "error"  # A finite R2 without same-report validity cannot pass acceptance.
    order["acceptance_criteria"] = [{"criterion_id": "quality", "metric": "r2", "operator": "gte",
                                    "threshold": threshold, "scope": "end_to_end", "unit": "1", "required": True}]
    # Establish this synthetic fixture's immutable order before inspection.
    with repo._connect() as connection:
        connection.execute("UPDATE production_orders SET order_json=? WHERE order_id=?",
                           (json.dumps(order), order["order_id"]))
    raw = (root / "card.json").read_bytes()
    result = completion.inspect_tpe_completion(repo, tmp_path, root.name)
    assert result["acceptance"]["status"] == expected
    assert result["summary"]["acceptance_status"] == expected
    assert repo.get_run(root.name)["status"] == "running"
    assert (root / "card.json").read_bytes() == raw


@pytest.mark.parametrize("fault", ["pending", "failed", "succeeded", "canceled", "canceling",
                                  "missing_bill", "unsettled", "bill_phase", "publication_phase", "bill_cost"])
def test_completion_rejects_noncurrent_or_unsettled_delivery(tmp_path, monkeypatch, fault):
    repo, order, root, report = published(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    if fault in {"pending", "failed", "succeeded", "canceled", "canceling"}:
        run["status"] = fault
    elif fault == "missing_bill":
        run.pop("tpe_publication_settlement")
    elif fault == "unsettled":
        run["tpe_publication_settlement"]["settlement_performed"] = False
    elif fault == "bill_phase":
        run["tpe_publication_settlement"]["phase"] = "commit_uncertain"
    elif fault == "publication_phase":
        run["tpe_publication"]["phase"] = "publishing"
    else:
        run["tpe_publication_settlement"]["charged_seconds"] = 0.
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    with pytest.raises(ValueError):
        completion.inspect_tpe_completion(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == run


@pytest.mark.parametrize("fault", ["card", "ancestor", "run", "cancel", "delivery", "report"])
def test_completion_rechecks_evidence_after_acceptance(tmp_path, monkeypatch, fault):
    repo, order, root, report = published(tmp_path, monkeypatch)
    original = completion.evaluate_acceptance
    token = CancellationToken()

    def changed(*args, **kwargs):
        value = original(*args, **kwargs)
        if fault == "card":
            (root / "card.json").write_text("{}")
        elif fault in {"ancestor", "run"}:
            run_id = "run" if fault == "ancestor" else root.name
            repo.upsert_run({**repo.get_run(run_id), "unexpected": True})
        elif fault == "cancel":
            token.request("stop before completion")
        elif fault == "delivery":
            monkeypatch.setattr(completion, "load_published_tpe_delivery", lambda *a, **k:
                                NodeExecutionResult(outputs={"summary": {"r2": .1}}))
        else:
            report["charged_seconds"] += 1
        return value
    monkeypatch.setattr(completion, "evaluate_acceptance", changed)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        completion.inspect_tpe_completion(repo, tmp_path, root.name, cancellation_token=token)
    assert repo.get_run(root.name)["status"] == "running"
