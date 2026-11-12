"""Cleanup explanation stays non-executable for every inspection outcome."""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cleanup_preview import cleanup_preview
from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_artifacts import case as case
from tests.service.test_run_references import dump


def reports():
    return ({"job_id": "target", "status": "succeeded"},
            {"job_id": "target", "status": "files_verified", "pending_checks": ["model_payload"], "issues": []},
            {"job_id": "target", "status": "scanned", "references": [], "excluded_scopes": ["external_platform"], "issues": []})


def test_verified_without_references_still_has_blockers_and_no_plan():
    args = reports()
    before = copy.deepcopy(args)
    result = cleanup_preview(*args)
    assert result["status"] == "blocked" and not result["cleanup_allowed"]
    assert not result["execution_supported"] and not result["observations_atomic"]
    assert result["estimated_reclaimable_bytes"] is None
    assert {b["code"] for b in result["blockers"]} == {"CLEANUP_EXECUTION_UNAVAILABLE", "OBSERVATIONS_NOT_ATOMIC",
        "ARTIFACT_SEMANTICS_UNVERIFIED", "REFERENCE_COVERAGE_INCOMPLETE"}
    assert "actions" not in result and "plan_id" not in result
    assert args == before


@pytest.mark.parametrize("status", ["invalid", "incomplete", "not_checked"])
def test_unverified_artifacts_are_explicit_blocker(status):
    info, artifacts, references = reports()
    artifacts["status"] = status
    artifacts["issues"] = [{"code": "SOURCE_MISSING"}]
    result = cleanup_preview(info, artifacts, references)
    assert "ARTIFACT_INSPECTION_NOT_VERIFIED" in {b["code"] for b in result["blockers"]}
    assert result["checks"]["artifact_issue_codes"] == ["SOURCE_MISSING"]


@pytest.mark.parametrize("status", ["incomplete", "not_checked"])
def test_partial_reference_findings_remain_blocked(status):
    info, artifacts, references = reports()
    references.update(status=status, references=[{"owner_id": "another"}])
    result = cleanup_preview(info, artifacts, references)
    assert {"REFERENCE_SCAN_NOT_COMPLETE", "REFERENCE_DECLARATIONS_FOUND"} <= {b["code"] for b in result["blockers"]}
    assert result["checks"]["reference_declaration_count"] == 1


def test_wrong_target_and_non_success_cannot_be_combined():
    info, artifacts, references = reports()
    info["status"] = "running"
    artifacts["job_id"] = "other"
    result = cleanup_preview(info, artifacts, references)
    assert not result["checks"]
    assert {"RUN_NOT_SUCCEEDED", "INSPECTION_CONTEXT_MISMATCH"} <= {b["code"] for b in result["blockers"]}


def test_http_runs_real_readers_without_changing_artifacts_or_database(case):
    root = case["root"]
    with TestClient(create_app(jobs_dir=root.parent)) as client:
        manager = client.app.state.manager
        source_info, source_order = case["source_lookup"]("source-run")
        source_order["order_id"] = "source-order"
        (root.parent / "source-run/order.json").write_text(json.dumps(source_order))
        case["order"]["order_id"] = "target-order"
        case["info"]["order_id"] = "target-order"
        for info, order in ((source_info, source_order), (case["info"], case["order"])):
            manager._orders.reserve(order=order, job_id=info["job_id"], request_fingerprint="a" * 64, idempotency_key=None)
            manager._orders.upsert_run(info)
        before_db = dump(manager._orders)
        paths = [p for directory in (root, root.parent / "source-run") for p in directory.rglob("*") if p.is_file()]
        before = {p: p.read_bytes() for p in paths}
        response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["checks"]["artifacts_status"] == "files_verified", report
        assert report["checks"]["references_status"] == "scanned"
        assert not report["cleanup_allowed"] and report["blockers"]
        assert client.post("/jobs/absent/cnn-temporal-cleanup/preview").status_code == 404
        assert dump(manager._orders) == before_db
        assert {p: p.read_bytes() for p in paths} == before
